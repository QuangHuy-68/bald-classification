"""Kiểm tra src/utils/metrics.py.  Chạy: python -m pytest"""
import numpy as np
import pytest

from src.utils.metrics import (
    compute_metrics, find_best_threshold, load_threshold, report_text, save_threshold,
    threshold_file, to_pred,
)


def test_perfect_predictions():
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.8, 0.9]
    m = compute_metrics(y_true, y_prob)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_all_wrong():
    m = compute_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert m["accuracy"] == 0.0
    assert m["confusion_matrix"] == [[0, 2], [2, 0]]


def test_confusion_matrix_layout():
    # hàng = nhãn thật, cột = dự đoán; 1 ảnh notbald (0) bị đoán thành bald (1)
    m = compute_metrics([0, 0, 1], [0.9, 0.1, 0.9])
    assert m["confusion_matrix"] == [[1, 1], [0, 1]]
    assert m["per_class"]["notbald"]["recall"] == 0.5
    assert m["per_class"]["bald"]["precision"] == 0.5
    assert m["per_class"]["notbald"]["support"] == 2


def test_threshold_changes_prediction():
    y_prob = np.array([0.3, 0.6])
    assert to_pred(y_prob, 0.5).tolist() == [0, 1]
    assert to_pred(y_prob, 0.7).tolist() == [0, 0]
    assert to_pred(y_prob, 0.2).tolist() == [1, 1]


def test_single_class_has_no_auc():
    m = compute_metrics([1, 1, 1], [0.7, 0.8, 0.4])
    assert m["roc_auc"] is None
    assert m["accuracy"] == pytest.approx(2 / 3)


def test_balanced_accuracy_with_imbalanced_classes():
    # 3 notbald đúng hết, 1 bald sai -> accuracy 0.75 nhưng balanced 0.5
    m = compute_metrics([0, 0, 0, 1], [0.1, 0.1, 0.1, 0.1])
    assert m["accuracy"] == 0.75
    assert m["balanced_accuracy"] == 0.5


def test_find_best_threshold_separates_classes():
    # Mọi ngưỡng trong (0.30, 0.70] đều tách đúng -> chọn ngưỡng gần 0.5 nhất
    threshold, score = find_best_threshold([0, 0, 1, 1], [0.2, 0.3, 0.7, 0.8])
    assert score == 1.0
    assert threshold == 0.5


def test_find_best_threshold_moves_when_needed():
    # ảnh bald có P(bald) thấp (0.35, 0.4) -> ngưỡng phải hạ xuống dưới 0.5
    threshold, score = find_best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.35, 0.4])
    assert score == 1.0
    assert 0.2 < threshold <= 0.35


def test_threshold_file_roundtrip(tmp_path):
    model = tmp_path / "best_model.keras"
    assert load_threshold(model) is None
    save_threshold(model, 0.46, 0.91)
    assert threshold_file(model).name == "best_model.threshold.json"
    assert load_threshold(model) == 0.46


def test_report_text_names_both_classes():
    text = report_text([0, 1], [0.2, 0.8])
    assert "bald" in text and "notbald" in text