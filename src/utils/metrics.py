"""Tính các chỉ số đánh giá cho bài toán 2 lớp bald / notbald."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.data.dataset import CLASSES

LABELS = list(range(len(CLASSES)))  # [0, 1]


def to_pred(y_prob, threshold=0.5):
    """Xác suất notbald -> nhãn dự đoán (0 = bald, 1 = notbald)."""
    return (np.asarray(y_prob) >= threshold).astype(np.int64)


def compute_metrics(y_true, y_prob, threshold=0.5):
    """Trả về dict gồm accuracy, precision / recall / F1 (từng lớp và macro),
    ROC-AUC và ma trận nhầm lẫn.

    y_true: nhãn thật (0 / 1)
    y_prob: xác suất notbald do model dự đoán
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = to_pred(y_prob, threshold)

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }
        for i, name in enumerate(CLASSES)
    }
    # ROC-AUC chỉ tính được khi y_true có đủ 2 lớp
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) == 2 else None

    return {
        "n_samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "roc_auc": roc_auc,
        "per_class": per_class,
        # hàng = nhãn thật, cột = nhãn dự đoán, theo thứ tự CLASSES
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def report_text(y_true, y_prob, threshold=0.5):
    """Bảng classification report dạng chữ của sklearn."""
    return classification_report(
        np.asarray(y_true, dtype=np.int64),
        to_pred(y_prob, threshold),
        labels=LABELS,
        target_names=list(CLASSES),
        digits=4,
        zero_division=0,
    )