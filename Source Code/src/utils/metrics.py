"""Tính các chỉ số đánh giá cho bài toán 2 lớp bald / notbald."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.data.dataset import CLASSES

LABELS = list(range(len(CLASSES)))  # [0, 1]


def to_pred(y_prob, threshold=0.5):
    """P(bald) -> nhãn dự đoán (0 = notbald, 1 = bald)."""
    return (np.asarray(y_prob) >= threshold).astype(np.int64)


def compute_metrics(y_true, y_prob, threshold=0.5):
    """Trả về dict gồm accuracy, precision / recall / F1 (từng lớp và macro),
    ROC-AUC và ma trận nhầm lẫn.

    y_true: nhãn thật (0 / 1)
    y_prob: P(bald) do model dự đoán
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
        # = trung bình recall của các lớp có trong y_true (định nghĩa của sklearn)
        "balanced_accuracy": float(np.mean(r[s > 0])) if s.sum() else 0.0,
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "roc_auc": roc_auc,
        "per_class": per_class,
        # hàng = nhãn thật, cột = nhãn dự đoán, theo thứ tự CLASSES
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def find_best_threshold(y_true, y_prob, low=0.05, high=0.95, step=0.01, smooth=0.05):
    """Chọn ngưỡng theo balanced accuracy trên tập VAL (ý tưởng từ notebook của Tuyền).

    Tập val nhỏ (~120 ảnh) nên điểm theo ngưỡng rất "răng cưa": chọn đúng đỉnh cao
    nhất dễ bám theo nhiễu. Vì vậy điểm được lấy trung bình trong khoảng +-smooth
    quanh mỗi ngưỡng rồi mới chọn. Hoà điểm -> chọn ngưỡng gần 0.5 nhất.

    Chỉ được gọi trên tập VAL, không bao giờ trên tập test.
    Trả về (ngưỡng, balanced accuracy thật tại ngưỡng đó).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    grid = np.round(np.arange(low, high + step / 2, step), 2)
    scores = np.array([balanced_accuracy_score(y_true, to_pred(y_prob, t)) for t in grid])

    k = 2 * int(round(smooth / step)) + 1
    window = np.ones(k)
    smoothed = np.convolve(scores, window, "same") / np.convolve(np.ones_like(scores), window, "same")

    candidates = np.flatnonzero(np.isclose(smoothed, smoothed.max()))
    i = candidates[np.argmin(np.abs(grid[candidates] - 0.5))]
    return float(grid[i]), float(scores[i])


def threshold_file(model_path):
    """File lưu ngưỡng đã chọn trên val, nằm cạnh model.
    Ví dụ: models/best_model.keras -> models/best_model.threshold.json"""
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}.threshold.json")


def save_threshold(model_path, threshold, val_balanced_accuracy):
    threshold_file(model_path).write_text(json.dumps({
        "threshold": threshold,
        "val_balanced_accuracy": round(val_balanced_accuracy, 4),
        "note": "Tuned on the validation set. Predict bald when P(bald) >= threshold.",
    }, indent=2), encoding="utf-8")


def load_threshold(model_path, default=None):
    """Ngưỡng đã lưu của model, hoặc default nếu chưa có file."""
    path = threshold_file(model_path)
    if not path.exists():
        return default
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])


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