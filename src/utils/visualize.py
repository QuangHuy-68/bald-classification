"""Vẽ biểu đồ đánh giá và lưu ra file PNG.

Dùng matplotlib.figure.Figure (không dùng pyplot) nên chạy được
cả khi không có màn hình và không mở cửa sổ nào.
"""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve

from src.data.dataset import CLASSES, DISPLAY_NAMES

NAMES = [DISPLAY_NAMES[c] for c in CLASSES]


def _save(fig, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def plot_confusion_matrix(cm, out_path, title="Confusion matrix"):
    """Ma trận nhầm lẫn: mỗi ô ghi số lượng và % theo hàng (theo nhãn thật)."""
    cm = np.asarray(cm)
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig = Figure(figsize=(4.8, 4.2))
    ax = fig.subplots()
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if row_pct[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n{row_pct[i, j]:.1%}",
                    ha="center", va="center", color=color, fontsize=11)
    ax.set_xticks(range(len(NAMES)), NAMES)
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    return _save(fig, out_path)


def plot_roc_curve(y_true, y_prob, out_path, roc_auc=None, title="ROC curve"):
    """Đường ROC, lớp dương là notbald."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig = Figure(figsize=(4.8, 4.2))
    ax = fig.subplots()
    label = "Model" if roc_auc is None else f"Model (AUC = {roc_auc:.3f})"
    ax.plot(fpr, tpr, lw=2, label=label)
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="Random")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    return _save(fig, out_path)


def plot_prob_hist(y_true, y_prob, out_path, threshold=0.5,
                   title="Predicted probability by true class"):
    """Phân bố xác suất notbald theo nhãn thật: 2 cột càng tách xa càng tốt."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fig = Figure(figsize=(5.6, 3.6))
    ax = fig.subplots()
    bins = np.linspace(0, 1, 21)
    for idx, name in enumerate(NAMES):
        ax.hist(y_prob[y_true == idx], bins=bins, alpha=0.6, label=f"True: {name}")
    ax.axvline(threshold, color="black", ls="--", lw=1, label=f"Threshold = {threshold}")
    ax.set_xlabel("P(Not bald)")
    ax.set_ylabel("Number of images")
    ax.set_title(title)
    ax.legend()
    return _save(fig, out_path)


def plot_misclassified(images, y_true, y_prob, out_path, threshold=0.5,
                       max_images=16, filenames=None, title="Misclassified images"):
    """Lưới các ảnh bị đoán sai, sắp xếp theo mức độ tự tin (sai nặng nhất trước).

    Trả về None nếu không có ảnh nào sai.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    wrong = np.flatnonzero(y_pred != y_true)
    if len(wrong) == 0:
        return None
    confidence = np.where(y_pred[wrong] == 1, y_prob[wrong], 1 - y_prob[wrong])
    wrong = wrong[np.argsort(-confidence)][:max_images]

    cols = min(4, len(wrong))
    rows = int(np.ceil(len(wrong) / cols))
    fig = Figure(figsize=(3 * cols, 3.3 * rows), layout="constrained")
    axes = np.atleast_1d(fig.subplots(rows, cols)).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, wrong):
        conf = y_prob[i] if y_pred[i] == 1 else 1 - y_prob[i]
        ax.imshow(images[i])
        caption = f"True: {NAMES[y_true[i]]}\nPred: {NAMES[y_pred[i]]} ({conf:.0%})"
        if filenames is not None:
            caption = f"{Path(filenames[i]).name}\n{caption}"
        ax.set_title(caption, fontsize=8, color="crimson")
    fig.suptitle(title)
    return _save(fig, out_path)