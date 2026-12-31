"""Backend của web dashboard khi chạy trên Vercel (bản nhẹ của src/api.py).

Khác src/api.py:
  - Dự đoán bằng model ONNX + onnxruntime (không cần TensorFlow, vừa giới hạn của Vercel).
    Model nhỏ nằm sẵn trong models/; model lớn (best_model, 200 MB) được tải từ URL trong
    site_data/config.json ở lần dự đoán đầu tiên rồi giữ trong RAM.
  - Số liệu các trang Results / Dataset đã được tính sẵn thành JSON trong site_data/.
  - Trang web và ảnh thu nhỏ là file tĩnh trong public/ (Vercel phục vụ từ CDN).
Thư mục này do deploy/build_vercel.py tạo ra; đừng sửa trực tiếp bản trong deploy/vercel_build/.

Chạy thử trên máy (cần requirements.txt ở thư mục này):
    uvicorn app:app --port 8000
"""
import io
import json
import os
import random
import threading
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from PIL import UnidentifiedImageError

from src.data.dataset import DISPLAY_NAMES, load_image

ROOT = Path(os.environ.get("BALD_SITE_DIR", Path(__file__).resolve().parent))
SITE = ROOT / "site_data"
MAX_UPLOAD_MB = 4.5          # giới hạn request của Vercel
UNSURE_MARGIN = 0.15         # giống src/api.py
INPUT_NAME = "image_0_255"

app = FastAPI(title="Bald classification", docs_url="/api/docs", redoc_url=None)


@lru_cache(maxsize=None)
def site_json(name):
    path = SITE / name
    if not path.is_file():
        raise HTTPException(404, f"Missing {name}. Rebuild with deploy/build_vercel.py.")
    return json.loads(path.read_text(encoding="utf-8"))


def model_entries():
    """{tên file: {threshold, path hoặc url}} theo thứ tự trong config (model mặc định đầu tiên)."""
    return {m["file"]: m for m in site_json("config.json")["models"]}


# ---------------- số liệu tính sẵn ----------------
@app.get("/api/results")
def results():
    return site_json("results.json")


@app.get("/api/data")
def data():
    return site_json("data.json")


@app.get("/api/history/{model}")
def history(model: str):
    if model not in {t["model"] for t in site_json("results.json")["trained"]}:
        raise HTTPException(404, f"No training history for '{model}'.")
    return site_json(f"history/{model}.json")


@app.get("/api/samples")
def samples(split: str = Query("test", pattern="^(train|val|test)$"),
            label: str | None = Query(None, pattern="^(bald|notbald)$"),
            n: int = Query(12, ge=1, le=60), seed: int = 0):
    rows = site_json("splits.json")[split]
    if label:
        rows = [r for r in rows if r["label"] == label]
    return random.Random(seed).sample(rows, min(n, len(rows)))


# ---------------- dự đoán ----------------
_lock = threading.Lock()
_sessions = {}


def load_session(entry):
    """Tạo phiên onnxruntime cho 1 model: từ file đi kèm, hoặc tải về từ URL (giữ trong RAM)."""
    import onnxruntime as ort

    if entry.get("path"):
        source = str(ROOT / entry["path"])
    else:
        with urllib.request.urlopen(entry["url"], timeout=120) as resp:
            source = resp.read()
    return ort.InferenceSession(source, providers=["CPUExecutionProvider"])


def get_session(name):
    with _lock:  # 2 yêu cầu cùng lúc không tải model 2 lần
        if name not in _sessions:
            _sessions[name] = load_session(model_entries()[name])
        return _sessions[name]


@app.get("/api/models")
def models():
    return [{"file": name, "threshold": m["threshold"], "tuned": True} for name, m in model_entries().items()]


@app.post("/api/predict")
def predict(file: UploadFile = File(...), model: str | None = Form(None)):
    found = model_entries()
    name = model or next(iter(found))
    if name not in found:
        raise HTTPException(400, f"Unknown model '{name}'.")
    raw = file.file.read(int(MAX_UPLOAD_MB * 1024 * 1024) + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The photo is larger than {MAX_UPLOAD_MB} MB.")
    try:
        x = load_image(io.BytesIO(raw)).astype(np.float32)[None]
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "This file is not an image we can read. Use JPG, PNG, WEBP or HEIC.")
    try:
        p_bald = float(np.asarray(get_session(name).run(None, {INPUT_NAME: x})[0]).reshape(-1)[0])
    except Exception as err:  # tải model lỗi hoặc file hỏng
        _sessions.pop(name, None)
        raise HTTPException(503, f"Cannot run model {name}: {err}")
    threshold = found[name]["threshold"]
    return {
        "model": name,
        "p_bald": p_bald,
        "threshold": threshold,
        "label": DISPLAY_NAMES["bald" if p_bald >= threshold else "notbald"],
        "uncertain": abs(p_bald - threshold) < UNSURE_MARGIN,
    }


# Chạy trên máy: phục vụ luôn public/. Trên Vercel (biến VERCEL có sẵn) CDN lo phần này.
if not os.environ.get("VERCEL") and (ROOT / "public").is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=ROOT / "public", html=True), name="public")
