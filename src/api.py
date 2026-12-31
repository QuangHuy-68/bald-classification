"""Backend cho web dashboard (thư mục web/): API JSON + dự đoán ảnh + phục vụ trang web.

Chạy từ thư mục gốc dự án:
    python -m src.api                  # mở http://127.0.0.1:8000
    python -m src.api --port 8080

API (đọc file có sẵn trong outputs/, data/ và models/, không train gì):
    GET  /api/results            benchmark, kết quả test của best_model, so sánh backbone
    GET  /api/history/{model}    lịch sử train theo epoch
    GET  /api/data               số ảnh bị loại, chia train / val / test, ảnh bị CLIP loại
    GET  /api/samples            ảnh ngẫu nhiên của 1 tập (để thử hoặc xem mẫu)
    GET  /api/models             các model dự đoán được, kèm ngưỡng
    POST /api/predict            tải ảnh lên (form: file, model) -> P(bald), nhãn
    GET  /images/{filepath}      ảnh thu nhỏ từ data/raw
"""
import argparse
import io
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.data.dataset import CLASSES, DISPLAY_NAMES, load_image, open_rgb
from src.models.predictor import list_models, load_predictor, release
from src.utils import reports
from src.utils.metrics import load_threshold

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
SPLITS_DIR = ROOT / "data" / "splits"
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
WEB_DIR = ROOT / "web"

PREFERRED_MODEL = "best_model"
MAX_UPLOAD_MB = 20
THUMB_SIZES = (160, 320, 640)
UNSURE_MARGIN = 0.15  # giống app Streamlit: cách ngưỡng < 0.15 -> "không chắc chắn"

app = FastAPI(title="Bald classification", docs_url="/api/docs", redoc_url=None)


# ---------------- tiện ích ----------------
def records(df):
    """DataFrame -> list dict cho JSON (NaN -> null, số numpy -> số Python)."""
    if df is None:
        return None
    return [
        {k: (None if isinstance(v, float) and np.isnan(v) else v.item() if hasattr(v, "item") else v)
         for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]


# ---------------- kết quả model ----------------
@app.get("/api/results")
def results():
    bench = reports.load_benchmark(OUT_DIR)
    met = reports.load_metrics("best_model", "test", OUT_DIR)
    pred = reports.load_predictions("best_model", "test", OUT_DIR)
    comp = reports.load_comparison(OUT_DIR)

    test = None
    if met is not None and pred is not None:
        cm = met["confusion_matrix"]
        test = {
            "n": met["n_samples"],
            "threshold": met["threshold"],
            "accuracy": met["accuracy"],
            "balanced_accuracy": met["balanced_accuracy"],
            "macro_f1": met["macro_f1"],
            "roc_auc": met["roc_auc"],
            "correct": cm[0][0] + cm[1][1],
            # hàng = nhãn thật, cột = dự đoán, theo thứ tự CLASSES (notbald, bald)
            "confusion": {"classes": [DISPLAY_NAMES[c] for c in CLASSES], "matrix": cm},
            "per_class": [{"class": DISPLAY_NAMES[c], **met["per_class"][c]} for c in CLASSES],
            "roc": records(reports.roc_points(pred).round(4)),
            "histogram": records(reports.prob_histogram(pred)),
            "threshold_bin": reports.threshold_bin(met["threshold"]),
            "mistakes": records(reports.mistakes(pred)[["filepath", "label", "pred", "prob_bald", "error"]]),
        }

    return {
        "chosen": None if bench is None else {
            "model": bench.iloc[0]["model"], "name": bench.iloc[0]["name"], "file": bench.iloc[0]["file"]},
        "benchmark": records(bench),
        "has_test_scores": bench is not None and "test_acc" in bench and bool(bench["test_acc"].notna().all()),
        "test": test,
        "comparison": records(comp),
        "trained": [{"model": m, "name": reports.display_name(m)} for m in reports.trained_models(OUT_DIR)],
    }


@app.get("/api/history/{model}")
def history(model: str):
    if model not in reports.trained_models(OUT_DIR):  # chỉ nhận tên có sẵn, không ghép đường dẫn tuỳ ý
        raise HTTPException(404, f"No training history for '{model}'.")
    hist = reports.load_history(model, OUT_DIR)
    cols = [c for c in ("epoch", "auc", "val_auc", "loss", "val_loss", "phase") if c in hist]
    summary = reports.load_train_summary(model, OUT_DIR) or {}
    return {
        "model": model,
        "name": reports.display_name(model),
        "rows": records(hist[cols]),
        "train_minutes": summary.get("train_minutes"),
        "kept": summary.get("chosen"),
    }


# ---------------- dữ liệu ----------------
@app.get("/api/data")
def data():
    s = reports.data_summary(SPLITS_DIR)
    if s is None:
        raise HTTPException(404, "No data split yet. Run: python -m src.data.split")
    removed = s["removed_rows"]
    not_photo = []
    if removed is not None:
        flagged = removed[removed["reason"] == "not_photo"][["filepath", "label"]]
        scores = reports.read_csv(RAW_DIR / "clip_scores.csv")
        if scores is not None:
            flagged = flagged.merge(scores[["filepath", "hair_photo_probability"]], on="filepath", how="left")
        not_photo = records(flagged)
    return {
        "raw": s["raw"], "removed": s["removed"], "kept": s["kept"], "relabeled": s["relabeled"],
        "splits": records(s["splits"]),
        "reasons": records(s["reasons"]),
        "not_photo": not_photo,
    }


@app.get("/api/samples")
def samples(split: str = Query("test", pattern="^(train|val|test)$"),
            label: str | None = Query(None, pattern="^(bald|notbald)$"),
            n: int = Query(12, ge=1, le=60), seed: int = 0):
    df = reports.read_csv(SPLITS_DIR / f"{split}.csv")
    if df is None:
        raise HTTPException(404, "No data split yet. Run: python -m src.data.split")
    if label:
        df = df[df["label"] == label]
    df = df.sample(min(n, len(df)), random_state=seed)
    return records(df[["filepath", "label"]])


# ---------------- dự đoán ----------------
_lock = threading.Lock()
_loaded = {}  # giữ 1 model trong RAM; đổi model thì giải phóng model cũ


def available_models():
    return {p.name: p for p in list_models(MODELS_DIR, PREFERRED_MODEL)}


def get_predictor(path):
    if path not in _loaded:
        _loaded.clear()
        release()
        _loaded[path] = load_predictor(path)
    return _loaded[path]


def warm_up():
    """Nạp sẵn model mặc định (best_model) để lần dự đoán đầu tiên không phải chờ."""
    found = available_models()
    if not found:
        return
    with _lock:
        try:
            get_predictor(next(iter(found.values())))
            print("Model loaded, ready to predict.")
        except Exception as err:
            _loaded.clear()
            print(f"Could not preload the model: {err}")


@app.get("/api/models")
def models():
    out = []
    for name, path in available_models().items():
        tuned = load_threshold(path)
        out.append({"file": name, "threshold": 0.5 if tuned is None else tuned, "tuned": tuned is not None})
    return out


@app.post("/api/predict")
def predict(file: UploadFile = File(...), model: str | None = Form(None)):
    found = available_models()
    if not found:
        raise HTTPException(503, "No model file in models/. Put best_model.keras there first.")
    name = model or next(iter(found))
    if name not in found:
        raise HTTPException(400, f"Unknown model '{name}'.")
    raw = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The photo is larger than {MAX_UPLOAD_MB} MB.")
    try:
        x = load_image(io.BytesIO(raw))
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "This file is not an image we can read. Use JPG, PNG, WEBP or HEIC.")

    path = found[name]
    with _lock:  # TensorFlow / PyTorch: mỗi lúc 1 yêu cầu
        try:
            p_bald = float(get_predictor(path).predict_proba(x[None])[0])
        except Exception as err:  # model hỏng hoặc sai quy ước
            _loaded.clear()
            raise HTTPException(500, f"Cannot run model {name}: {err}")
    tuned = load_threshold(path)
    threshold = 0.5 if tuned is None else tuned
    return {
        "model": name,
        "p_bald": p_bald,
        "threshold": threshold,
        "label": DISPLAY_NAMES["bald" if p_bald >= threshold else "notbald"],
        "uncertain": abs(p_bald - threshold) < UNSURE_MARGIN,
    }


# ---------------- ảnh ----------------
@lru_cache(maxsize=512)
def _thumbnail(filepath, size):
    img = open_rgb(RAW_DIR / filepath)
    img.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@app.get("/thumbs/{size}/{filepath:path}")
def thumb(size: int, filepath: str):
    """Cùng ảnh với /images, đường dẫn dạng file tĩnh (bản Vercel có sẵn các file này)."""
    if size not in THUMB_SIZES:
        raise HTTPException(404, f"Size must be one of {THUMB_SIZES}.")
    return image(filepath, size)


@app.get("/images/{filepath:path}")
def image(filepath: str, size: int = 320):
    path = (RAW_DIR / filepath).resolve()
    if not path.is_relative_to(RAW_DIR.resolve()) or not path.is_file():  # chặn ../ ra ngoài data/raw
        raise HTTPException(404, "Image not found. Download the dataset into data/raw/.")
    size = min(THUMB_SIZES, key=lambda s: abs(s - size))
    try:
        body = _thumbnail(path.relative_to(RAW_DIR.resolve()).as_posix(), size)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(404, "Cannot read this image.")
    return Response(body, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


# Trang web tĩnh (đặt sau cùng để không che các đường /api)
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description="Chạy web dashboard")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 để máy khác trong mạng LAN mở được")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-preload", action="store_true", help="không nạp sẵn model khi khởi động")
    args = ap.parse_args()
    if not args.no_preload:
        threading.Thread(target=warm_up, daemon=True).start()
    # Output chuyển ra file trên Windows dùng bảng mã cp1252: thay ký tự lạ thay vì báo lỗi
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(f"Mở http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
