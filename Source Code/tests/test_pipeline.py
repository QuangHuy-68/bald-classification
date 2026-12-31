"""Chạy thử evaluate_model + run_benchmark trên dữ liệu giả rất nhỏ.  Chạy: python -m pytest"""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

from src.benchmark import RANK_BY, expand_models, promote_best, run_benchmark  # noqa: E402
from src.data.dataset import IMG_SIZE  # noqa: E402
from src.evaluate import evaluate_model  # noqa: E402
from src.utils.metrics import load_threshold  # noqa: E402


@pytest.fixture
def tiny_project(tmp_path):
    """Thư mục raw + splits giả: ảnh bald sáng, ảnh notbald tối."""
    raw, splits = tmp_path / "raw", tmp_path / "splits"
    rows = []
    for label, value in (("bald", 220), ("notbald", 30)):
        (raw / label).mkdir(parents=True)
        for i in range(4):
            path = f"{label}/{label}_{i}.png"
            Image.new("RGB", (40 + 10 * i, 30), (value, value, value)).save(raw / path)
            rows.append({"filepath": path, "label": label, "original_name": path})
    splits.mkdir()
    df = pd.DataFrame(rows)
    df.to_csv(splits / "val.csv", index=False)
    df.to_csv(splits / "test.csv", index=False)
    return raw, splits, tmp_path / "outputs"


def brightness_model(path, sign=1.0):
    """Model đúng quy ước: P(bald) tăng theo độ sáng ảnh (sign=-1: model đoán ngược)."""
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    x = tf.keras.layers.Dense(1, kernel_initializer=tf.keras.initializers.Constant(sign / 100),
                              bias_initializer=tf.keras.initializers.Constant(-sign * 1.25))(x)
    model = tf.keras.Model(inputs, tf.keras.layers.Activation("sigmoid")(x))
    model.save(path)
    return path


def test_evaluate_model_val_then_test(tiny_project, tmp_path):
    raw, splits, out = tiny_project
    model = brightness_model(tmp_path / "good.keras")

    val = evaluate_model(model, "val", raw_dir=raw, splits_dir=splits, out_dir=out)
    assert val["accuracy"] == 1.0
    threshold = load_threshold(model)           # ngưỡng được lưu cạnh model
    assert threshold == val["threshold"]

    test = evaluate_model(model, "test", raw_dir=raw, splits_dir=splits, out_dir=out)
    assert test["threshold"] == threshold       # test dùng lại ngưỡng của val
    saved = json.loads((out / "reports" / "good_test_metrics.json").read_text(encoding="utf-8"))
    assert saved["accuracy"] == 1.0
    pred = pd.read_csv(out / "predictions" / "good_test_predictions.csv")
    assert list(pred.columns) == ["filepath", "label", "prob_bald", "pred", "correct"]
    assert (out / "figures" / "good_test_confusion_matrix.png").exists()


def test_run_benchmark_ranks_by_validation(tiny_project, tmp_path):
    raw, splits, out = tiny_project
    good = brightness_model(tmp_path / "good.keras")
    bad = brightness_model(tmp_path / "bad.keras", sign=-1.0)

    df = run_benchmark([bad, good], test=True, raw_dir=raw, splits_dir=splits, out_dir=out,
                       latency_images=2)
    assert df["file"].tolist()[0] == "good.keras"
    assert df[RANK_BY[0]].is_monotonic_decreasing
    assert {"test_acc", "test_auc", "ms_per_image", "framework"} <= set(df.columns)
    assert (out / "reports" / "benchmark.csv").exists()
    assert not (tmp_path / "good.threshold.json").exists()   # benchmark không ghi ngưỡng


def test_promote_best_copies_model_and_threshold(tiny_project, tmp_path):
    raw, splits, out = tiny_project
    good = brightness_model(tmp_path / "good.keras")
    bad = brightness_model(tmp_path / "bad.keras", sign=-1.0)
    (tmp_path / "best_model.pt").write_text("old")            # best_model cũ khác định dạng

    df = run_benchmark([bad, good], raw_dir=raw, splits_dir=splits, out_dir=out,
                       latency_images=2, save_thresholds=True)
    best = promote_best(df, [bad, good])

    assert best == tmp_path / "best_model.keras"
    assert best.read_bytes() == good.read_bytes()
    assert not (tmp_path / "best_model.pt").exists()
    assert load_threshold(best) == load_threshold(good) == df["threshold"].iloc[0]


def test_expand_models_handles_wildcards(tmp_path):
    for name in ("a.keras", "b.pt", "best_model.keras"):
        (tmp_path / name).write_text("x")
    found = expand_models([str(tmp_path / "*.keras"), str(tmp_path / "*.pt")])
    assert [p.name for p in found] == ["a.keras", "b.pt"]          # best_model.* bị bỏ (bản sao)
    assert expand_models([str(tmp_path / "best_model.keras")])[0].name == "best_model.keras"
    with pytest.raises(SystemExit):
        expand_models([str(tmp_path / "*.onnx")])
