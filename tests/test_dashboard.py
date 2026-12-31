"""Test dashboard: hàm đọc báo cáo (src/utils/reports.py) và 3 trang của app (AppTest).

Dùng dữ liệu giả trong thư mục tạm, không cần model hay ảnh thật.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import reports

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "app.py"


# ---------------- dữ liệu giả ----------------
def make_outputs(root, with_test=True):
    out, splits = root / "outputs", root / "data" / "splits"
    for d in (out / "reports", out / "predictions", splits):
        d.mkdir(parents=True, exist_ok=True)

    bench = pd.DataFrame({
        "model": ["ensemble_cnx_effs_mnv2", "mobilenet_v2"],
        "file": ["ensemble_cnx_effs_mnv2.keras", "mobilenet_v2.keras"],
        "framework": ["keras", "keras"], "params_M": [50.4, 2.3], "size_mb": [195.0, 9.2],
        "threshold": [0.52, 0.49], "val_acc": [0.94, 0.95], "val_bacc": [0.94, 0.95],
        "val_f1": [0.94, 0.95], "val_auc": [0.99, 0.98], "ms_per_image": [190.0, 26.0],
    })
    if with_test:
        bench = bench.assign(test_acc=[0.90, 0.87], test_bacc=[0.90, 0.87],
                             test_f1=[0.90, 0.87], test_auc=[0.96, 0.94])
    bench.to_csv(out / "reports" / "benchmark.csv", index=False)

    pd.DataFrame({
        "backbone": ["mobilenet_v2", "convnext_tiny"], "params_M": [2.3, 27.8],
        "ms_per_image": [50, 170], "cv_auc": [0.94, 0.95], "cv_auc_std": [0.02, 0.01],
    }).to_csv(out / "reports" / "model_comparison.csv", index=False)

    n = 6
    pd.DataFrame({
        "auc": np.linspace(0.7, 0.99, n), "loss": np.linspace(0.6, 0.1, n),
        "val_auc": np.linspace(0.8, 0.98, n), "val_loss": np.linspace(0.5, 0.2, n),
        "phase": ["head"] * 4 + ["finetune"] * 2,
    }).to_csv(out / "reports" / "train_mobilenet_v2_history.csv", index=False)
    (out / "reports" / "train_mobilenet_v2.json").write_text(json.dumps(
        {"train_minutes": 3.3, "chosen": "finetune", "val_final": {"val_auc": 0.98}}))

    pred = pd.DataFrame({
        "filepath": ["bald/b1.jpg", "bald/b2.jpg", "bald/b3.jpg",
                     "notbald/n1.jpg", "notbald/n2.jpg", "notbald/n3.jpg"],
        "label": ["bald"] * 3 + ["notbald"] * 3,
        "prob_bald": [0.95, 0.80, 0.30, 0.05, 0.20, 0.90],
    })
    pred["pred"] = np.where(pred["prob_bald"] >= 0.52, "bald", "notbald")
    pred["correct"] = pred["pred"] == pred["label"]
    pred.to_csv(out / "predictions" / "best_model_test_predictions.csv", index=False)
    (out / "reports" / "best_model_test_metrics.json").write_text(json.dumps({
        "n_samples": 6, "threshold": 0.52, "accuracy": 4 / 6, "balanced_accuracy": 4 / 6,
        "macro_f1": 4 / 6, "roc_auc": 0.89,
        "per_class": {c: {"precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3, "support": 3}
                      for c in ("notbald", "bald")},
        "confusion_matrix": [[2, 1], [1, 2]],
    }))

    for split, k in (("train", 4), ("val", 2), ("test", 2)):
        pd.DataFrame({
            "filepath": [f"{c}/{split}_{c}_{i}.jpg" for c in ("bald", "notbald") for i in range(k)],
            "label": ["bald"] * k + ["notbald"] * k,
        }).to_csv(splits / f"{split}.csv", index=False)
    pd.DataFrame({
        "filepath": ["bald/x.jpg", "bald/y.jpg", "notbald/z.jpg"],
        "label": ["bald", "bald", "notbald"],
        "reason": ["duplicate", "duplicate", "not_photo"],
    }).to_csv(splits / "removed.csv", index=False)
    return out, splits


# ---------------- src/utils/reports.py ----------------
def test_missing_files_return_none(tmp_path):
    assert reports.load_benchmark(tmp_path) is None
    assert reports.load_metrics("best_model", "test", tmp_path) is None
    assert reports.data_summary(tmp_path) is None
    assert reports.trained_models(tmp_path) == []


def test_report_loaders(tmp_path):
    out, splits = make_outputs(tmp_path)
    bench = reports.load_benchmark(out)
    assert bench["name"].tolist() == ["Ensemble of 3 models", "MobileNetV2"]
    assert bench["rank"].tolist() == [1, 2]
    assert reports.load_comparison(out)["backbone"].iloc[0] == "convnext_tiny"  # sắp theo cv_auc
    assert reports.trained_models(out) == ["mobilenet_v2"]
    assert reports.load_history("mobilenet_v2", out)["epoch"].tolist() == [1, 2, 3, 4, 5, 6]

    s = reports.data_summary(splits)
    assert (s["kept"], s["removed"], s["raw"]) == (16, 3, 19)
    assert s["splits"]["Bald"].tolist() == [4, 2, 2]
    assert dict(zip(s["reasons"]["reason"], s["reasons"]["images"])) == {
        "Duplicate": 2, "Not a photo (CLIP)": 1}
    assert s["relabeled"] == 0

    pd.DataFrame({"filepath": ["bald/x.jpg"], "old_label": ["bald"], "label": ["notbald"]}).to_csv(
        splits / "relabeled.csv", index=False)
    assert reports.data_summary(splits)["relabeled"] == 1


def test_test_set_helpers(tmp_path):
    out, _ = make_outputs(tmp_path)
    met = reports.load_metrics("best_model", "test", out)
    pred = reports.load_predictions("best_model", "test", out)

    cm = reports.confusion_long(met)
    assert cm["count"].sum() == 6 and len(cm) == 4

    roc = reports.roc_points(pred)
    assert roc["fpr"].iloc[0] == 0 and roc["tpr"].iloc[-1] == 1

    hist = reports.prob_histogram(pred, n_bins=10)
    assert hist["Bald"].sum() == 3 and hist["Not bald"].sum() == 3
    assert reports.threshold_bin(0.52, 10) == "0.50"
    assert reports.threshold_bin(1.0, 10) == "0.90"  # ngưỡng 1.0 rơi vào bin cuối

    wrong = reports.mistakes(pred)
    assert wrong["filepath"].tolist() == ["notbald/n3.jpg", "bald/b3.jpg"]  # sai tự tin hơn trước
    assert wrong["error"].tolist() == ["False bald", "Missed bald"]


# ---------------- các trang của app ----------------
@pytest.fixture
def app_with_fake_outputs(tmp_path, monkeypatch):
    """Trỏ dashboard_ui sang dữ liệu giả rồi trả về hàm tạo AppTest."""
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    monkeypatch.syspath_prepend(str(ROOT / "app"))
    import dashboard_ui

    def make(with_test=True):
        root = tmp_path / ("with_test" if with_test else "no_test")
        out, splits = make_outputs(root, with_test)
        monkeypatch.setattr(dashboard_ui, "OUT_DIR", out)
        monkeypatch.setattr(dashboard_ui, "SPLITS_DIR", splits)
        monkeypatch.setattr(dashboard_ui, "RAW_DIR", root / "raw")  # không có ảnh
        st.cache_data.clear()
        return AppTest.from_file(str(APP), default_timeout=60)

    yield make
    st.cache_data.clear()
    sys.modules.pop("dashboard_ui", None)


@pytest.mark.parametrize("with_test", [True, False])
def test_results_page(app_with_fake_outputs, with_test):
    at = app_with_fake_outputs(with_test)
    at.switch_page("app_pages/results.py").run()
    assert not at.exception
    assert [m.label for m in at.metric][:2] == ["Test accuracy", "Balanced accuracy"]
    assert at.metric[0].value == "66.7%"
    # đổi chỉ số và lọc ảnh sai: trang vẫn chạy
    at.segmented_control(key="results_score").set_value("ROC AUC").run()
    at.segmented_control(key="results_mistakes").set_value("Missed bald").run()
    assert not at.exception
    assert any("data/raw" in i.value for i in at.info)  # không có ảnh -> hướng dẫn tải dataset


def test_data_page(app_with_fake_outputs):
    at = app_with_fake_outputs()
    at.switch_page("app_pages/data.py").run()
    assert not at.exception
    assert [(m.label, m.value) for m in at.metric][:3] == [
        ("Raw photos", "19"), ("Removed", "3"), ("Kept", "16")]
    at.segmented_control(key="data_class").set_value("notbald").run()
    assert not at.exception


def test_pages_without_reports(tmp_path, monkeypatch):
    """Chưa có file kết quả nào: trang hiện hướng dẫn tạo, không lỗi."""
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    monkeypatch.syspath_prepend(str(ROOT / "app"))
    import dashboard_ui
    for name in ("OUT_DIR", "SPLITS_DIR", "RAW_DIR"):
        monkeypatch.setattr(dashboard_ui, name, tmp_path / name)
    st.cache_data.clear()
    for page in ("app_pages/results.py", "app_pages/data.py"):
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.switch_page(page).run()
        assert not at.exception
        assert at.info and at.code  # thông báo + lệnh để tạo file
    st.cache_data.clear()
    sys.modules.pop("dashboard_ui", None)
