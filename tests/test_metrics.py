"""Kiểm tra src/utils/metrics.py.  Chạy: python -m pytest"""
import numpy as np
import pytest

from src.utils.metrics import compute_metrics, report_text, to_pred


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
    # hàng = nhãn thật, cột = dự đoán; 1 ảnh bald bị đoán thành notbald
    m = compute_metrics([0, 0, 1], [0.9, 0.1, 0.9])
    assert m["confusion_matrix"] == [[1, 1], [0, 1]]
    assert m["per_class"]["bald"]["recall"] == 0.5
    assert m["per_class"]["notbald"]["precision"] == 0.5
    assert m["per_class"]["bald"]["support"] == 2


def test_threshold_changes_prediction():
    y_prob = np.array([0.3, 0.6])
    assert to_pred(y_prob, 0.5).tolist() == [0, 1]
    assert to_pred(y_prob, 0.7).tolist() == [0, 0]
    assert to_pred(y_prob, 0.2).tolist() == [1, 1]


def test_single_class_has_no_auc():
    m = compute_metrics([1, 1, 1], [0.7, 0.8, 0.4])
    assert m["roc_auc"] is None
    assert m["accuracy"] == pytest.approx(2 / 3)


def test_report_text_names_both_classes():
    text = report_text([0, 1], [0.2, 0.8])
    assert "bald" in text and "notbald" in text