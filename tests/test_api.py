"""Test backend của web dashboard (src/api.py) bằng dữ liệu giả và model giả.

Không cần TensorFlow hay ảnh thật: model được thay bằng một lớp trả về độ sáng của ảnh.
"""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import api
from tests.test_dashboard import make_outputs


class BrightnessPredictor:
    """Model giả: ảnh càng sáng thì P(bald) càng cao."""

    def predict_proba(self, x):
        return np.asarray(x, dtype=np.float64).mean(axis=(1, 2, 3)) / 255.0


def jpeg(color, size=(64, 48)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    out, splits = make_outputs(tmp_path)
    raw = tmp_path / "raw"
    (raw / "bald").mkdir(parents=True)
    (raw / "bald" / "b1.jpg").write_bytes(jpeg((200, 180, 160)))
    models = tmp_path / "models"
    models.mkdir()
    (models / "best_model.keras").write_bytes(b"fake")
    (models / "best_model.threshold.json").write_text('{"threshold": 0.6}')
    (models / "other.keras").write_bytes(b"fake")

    for name, value in {"OUT_DIR": out, "SPLITS_DIR": splits, "RAW_DIR": raw, "MODELS_DIR": models}.items():
        monkeypatch.setattr(api, name, value)
    monkeypatch.setattr(api, "load_predictor", lambda path: BrightnessPredictor())
    monkeypatch.setattr(api, "list_models", lambda d, preferred: sorted(d.glob("*.keras"), key=lambda p: p.stem != preferred))
    api._loaded.clear()
    api._thumbnail.cache_clear()
    yield TestClient(api.app)
    api._loaded.clear()


def test_results(client):
    r = client.get("/api/results").json()
    assert r["chosen"]["model"] == "ensemble_cnx_effs_mnv2"
    assert r["has_test_scores"] is True
    assert r["test"]["correct"] == 4 and r["test"]["n"] == 6
    assert len(r["test"]["mistakes"]) == 2
    assert r["trained"] == [{"model": "mobilenet_v2", "name": "MobileNetV2"}]


def test_history_only_known_models(client):
    assert len(client.get("/api/history/mobilenet_v2").json()["rows"]) == 6
    assert client.get("/api/history/convnext_tiny").status_code == 404
    assert client.get("/api/history/..%2F..%2Fsecrets").status_code == 404


def test_data_and_samples(client):
    d = client.get("/api/data").json()
    assert (d["raw"], d["removed"], d["kept"]) == (19, 3, 16)
    s = client.get("/api/samples", params={"split": "train", "label": "bald", "n": 3}).json()
    assert len(s) == 3 and all(x["label"] == "bald" for x in s)
    assert client.get("/api/samples", params={"split": "secret"}).status_code == 422


def test_models_and_predict(client):
    models = client.get("/api/models").json()
    assert [m["file"] for m in models] == ["best_model.keras", "other.keras"]
    assert models[0]["threshold"] == 0.6 and models[0]["tuned"] is True
    assert models[1]["threshold"] == 0.5 and models[1]["tuned"] is False

    bright = client.post("/api/predict", files={"file": ("a.jpg", jpeg((250, 250, 250)), "image/jpeg")}).json()
    assert bright["model"] == "best_model.keras" and bright["label"] == "Bald"
    dark = client.post("/api/predict", files={"file": ("b.jpg", jpeg((10, 10, 10)), "image/jpeg")},
                       data={"model": "other.keras"}).json()
    assert dark["label"] == "Not bald" and dark["threshold"] == 0.5


def test_predict_rejects_bad_input(client):
    r = client.post("/api/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400 and "not an image" in r.json()["detail"]
    r = client.post("/api/predict", files={"file": ("a.jpg", jpeg((1, 2, 3)), "image/jpeg")}, data={"model": "../x.keras"})
    assert r.status_code == 400


def test_images_stay_inside_raw_dir(client):
    r = client.get("/images/bald/b1.jpg", params={"size": 160})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert max(Image.open(io.BytesIO(r.content)).size) <= 160
    assert client.get("/images/bald/missing.jpg").status_code == 404
    assert client.get("/images/..%2F..%2Fpyproject.toml").status_code == 404


def test_thumbs_path_matches_static_layout(client):
    r = client.get("/thumbs/320/bald/b1.jpg")
    assert r.status_code == 200 and max(Image.open(io.BytesIO(r.content)).size) <= 320
    assert client.get("/thumbs/300/bald/b1.jpg").status_code == 404      # chỉ 160 / 320 / 640
    assert client.get("/thumbs/160/..%2F..%2Fpyproject.toml").status_code == 404


def test_web_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Bald or not" in r.text
