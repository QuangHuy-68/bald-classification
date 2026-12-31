"""Test backend bản Vercel (deploy/vercel/app.py) với dữ liệu tính sẵn giả và model giả.

Không cần onnxruntime: phiên ONNX được thay bằng một lớp trả về độ sáng trung bình của ảnh.
"""
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

APP_FILE = Path(__file__).resolve().parents[1] / "deploy" / "vercel" / "app.py"


class BrightnessSession:
    """Giống onnxruntime.InferenceSession: P(bald) = độ sáng trung bình / 255."""

    def run(self, outputs, feed):
        x = feed["image_0_255"]
        return [x.mean(axis=(1, 2, 3)).reshape(-1, 1) / 255.0]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    data = tmp_path / "site_data"
    write(data / "config.json", {"models": [
        {"file": "best_model.onnx", "threshold": 0.56, "url": "https://example.invalid/best_model.onnx"},
        {"file": "mobilenet_v2.onnx", "threshold": 0.46, "path": "models/mobilenet_v2.onnx"},
    ]})
    write(data / "results.json", {"trained": [{"model": "mobilenet_v2", "name": "MobileNetV2"}]})
    write(data / "history" / "mobilenet_v2.json", [{"epoch": 1, "val_auc": 0.9}])
    write(data / "data.json", {"raw": 3, "kept": 3})
    write(data / "splits.json", {
        "train": [{"filepath": "bald/a.jpg", "label": "bald"}],
        "val": [],
        "test": [{"filepath": f"{lab}/{lab}_{i}.jpg", "label": lab} for lab in ("bald", "notbald") for i in range(5)],
    })
    monkeypatch.setenv("BALD_SITE_DIR", str(tmp_path))
    monkeypatch.delenv("VERCEL", raising=False)
    spec = importlib.util.spec_from_file_location("vercel_app", APP_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    loaded = []
    monkeypatch.setattr(module, "load_session", lambda entry: loaded.append(entry["file"]) or BrightnessSession())
    return module, TestClient(module.app), loaded


def jpeg(value, size=(60, 40)):
    buf = io.BytesIO()
    Image.new("RGB", size, (value,) * 3).save(buf, format="JPEG")
    return buf.getvalue()


def test_precomputed_endpoints(site):
    _, client, _ = site
    assert client.get("/api/results").json()["trained"][0]["model"] == "mobilenet_v2"
    assert client.get("/api/data").json() == {"raw": 3, "kept": 3}
    assert client.get("/api/history/mobilenet_v2").status_code == 200
    assert client.get("/api/history/..%2Fconfig").status_code == 404   # chỉ tên model đã train


def test_samples_filter_and_repeat(site):
    _, client, _ = site
    first = client.get("/api/samples", params={"split": "test", "label": "bald", "n": 3, "seed": 7}).json()
    again = client.get("/api/samples", params={"split": "test", "label": "bald", "n": 3, "seed": 7}).json()
    assert first == again and len(first) == 3
    assert {r["label"] for r in first} == {"bald"}
    assert client.get("/api/samples", params={"split": "other"}).status_code == 422


def test_models_and_predict(site):
    _, client, loaded = site
    models = client.get("/api/models").json()
    assert [m["file"] for m in models] == ["best_model.onnx", "mobilenet_v2.onnx"]   # mặc định đầu tiên

    bright = client.post("/api/predict", files={"file": ("a.jpg", jpeg(250), "image/jpeg")}).json()
    assert bright["model"] == "best_model.onnx" and bright["label"] == "Bald" and bright["threshold"] == 0.56
    dark = client.post("/api/predict", files={"file": ("b.jpg", jpeg(10), "image/jpeg")},
                       data={"model": "mobilenet_v2.onnx"}).json()
    assert dark["label"] == "Not bald" and dark["p_bald"] < 0.46
    client.post("/api/predict", files={"file": ("c.jpg", jpeg(200), "image/jpeg")})
    assert loaded == ["best_model.onnx", "mobilenet_v2.onnx"]   # mỗi model chỉ nạp 1 lần


def test_predict_rejects_bad_input(site):
    _, client, _ = site
    r = client.post("/api/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400 and "not an image" in r.json()["detail"]
    r = client.post("/api/predict", files={"file": ("a.jpg", jpeg(100), "image/jpeg")}, data={"model": "../x.onnx"})
    assert r.status_code == 400
    big = b"\xff" * (5 * 1024 * 1024)
    assert client.post("/api/predict", files={"file": ("big.jpg", big, "image/jpeg")}).status_code == 413


def test_failed_model_download_is_retried(site, monkeypatch):
    module, client, _ = site
    calls = []

    def flaky(entry):
        calls.append(entry["file"])
        if len(calls) == 1:
            raise OSError("network down")
        return BrightnessSession()

    monkeypatch.setattr(module, "load_session", flaky)
    assert client.post("/api/predict", files={"file": ("a.jpg", jpeg(100), "image/jpeg")}).status_code == 503
    assert client.post("/api/predict", files={"file": ("a.jpg", jpeg(100), "image/jpeg")}).status_code == 200
    assert len(calls) == 2
