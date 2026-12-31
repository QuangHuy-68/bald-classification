"""Đọc các file kết quả trong outputs/ và data/splits/ cho dashboard.

Chỉ dùng pandas, không phụ thuộc Streamlit, để test được. File nào chưa có
thì hàm trả về None (dashboard sẽ hiện hướng dẫn tạo file đó).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.data.dataset import CLASSES, DISPLAY_NAMES

MODEL_NAMES = {
    "ensemble_cnx_effs_mnv2": "Ensemble of 3 models",
    "best_model": "Best model",
    "mobilenet_v2": "MobileNetV2",
    "resnet18": "ResNet18",
    "efficientnet_v2_s": "EfficientNetV2-S",
    "efficientnet_v2_b0": "EfficientNetV2-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
    "densenet121": "DenseNet121",
    "resnet50_v2": "ResNet50V2",
}
REMOVAL_REASONS = {
    "duplicate": "Duplicate",
    "label_conflict": "Label conflict",
    "not_photo": "Not a photo (CLIP)",
    "bad_label": "Unclear (checked by hand)",
}
SPLITS = ["train", "val", "test"]


def display_name(key):
    """Tên dễ đọc của model / backbone, giữ nguyên nếu không có trong bảng."""
    return MODEL_NAMES.get(key, key)


def read_csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_benchmark(out_dir="outputs"):
    """benchmark.csv (đã xếp hạng, dòng đầu là model được chọn) + cột name, rank."""
    df = read_csv(Path(out_dir) / "reports" / "benchmark.csv")
    if df is None:
        return None
    df.insert(0, "name", df["model"].map(display_name))
    df.insert(1, "rank", np.arange(1, len(df) + 1))
    return df


def load_comparison(out_dir="outputs"):
    """model_comparison.csv (so sánh backbone bằng linear probe), sắp theo cv_auc."""
    df = read_csv(Path(out_dir) / "reports" / "model_comparison.csv")
    if df is None:
        return None
    df.insert(0, "name", df["backbone"].map(display_name))
    return df.sort_values("cv_auc", ascending=False, ignore_index=True)


def trained_models(out_dir="outputs"):
    """Các model có lịch sử train theo epoch (train_<model>_history.csv)."""
    files = sorted((Path(out_dir) / "reports").glob("train_*_history.csv"))
    return [f.name[len("train_"):-len("_history.csv")] for f in files]


def load_history(model, out_dir="outputs"):
    """Lịch sử train theo epoch, thêm cột epoch đánh số liên tục 1..n."""
    df = read_csv(Path(out_dir) / "reports" / f"train_{model}_history.csv")
    if df is None:
        return None
    df.insert(0, "epoch", np.arange(1, len(df) + 1))
    return df


def load_train_summary(model, out_dir="outputs"):
    return read_json(Path(out_dir) / "reports" / f"train_{model}.json")


def load_metrics(stem="best_model", split="test", out_dir="outputs"):
    return read_json(Path(out_dir) / "reports" / f"{stem}_{split}_metrics.json")


def load_predictions(stem="best_model", split="test", out_dir="outputs"):
    return read_csv(Path(out_dir) / "predictions" / f"{stem}_{split}_predictions.csv")


def confusion_long(metrics):
    """Ma trận nhầm lẫn dạng dài: actual, predicted, count (cho heatmap)."""
    cm = metrics["confusion_matrix"]
    return pd.DataFrame(
        [
            {"predicted": DISPLAY_NAMES[p], "actual": DISPLAY_NAMES[a], "count": cm[i][j]}
            for i, a in enumerate(CLASSES)
            for j, p in enumerate(CLASSES)
        ]
    )


def per_class_table(metrics):
    rows = {
        DISPLAY_NAMES[c]: {k: metrics["per_class"][c][k] for k in ("precision", "recall", "f1", "support")}
        for c in CLASSES
    }
    return pd.DataFrame(rows).T


def roc_points(pred):
    """Đường ROC từ file dự đoán: cột fpr, tpr."""
    fpr, tpr, _ = roc_curve(pred["label"] == "bald", pred["prob_bald"])
    return pd.DataFrame({"fpr": fpr, "tpr": tpr})


def prob_histogram(pred, n_bins=20):
    """Số ảnh theo khoảng P(bald), tách theo nhãn thật: bin, Bald, Not bald."""
    edges = np.linspace(0, 1, n_bins + 1)
    out = {"bin": [f"{lo:.2f}" for lo in edges[:-1]]}
    for cls in reversed(CLASSES):  # Bald trước để màu khớp với các biểu đồ khác
        p = pred.loc[pred["label"] == cls, "prob_bald"].clip(0, 1 - 1e-9)
        out[DISPLAY_NAMES[cls]] = np.histogram(p, bins=edges)[0]
    return pd.DataFrame(out)


def threshold_bin(threshold, n_bins=20):
    """Nhãn của bin chứa ngưỡng (để vẽ markLine trên trục category)."""
    i = min(int(threshold * n_bins), n_bins - 1)
    return f"{i / n_bins:.2f}"


def mistakes(pred):
    """Các ảnh đoán sai, kèm loại lỗi, sắp theo độ tự tin (sai nặng nhất trước)."""
    wrong = pred[~pred["correct"].astype(bool)].copy()
    wrong["error"] = np.where(wrong["label"] == "bald", "Missed bald", "False bald")
    wrong["confidence"] = (wrong["prob_bald"] - 0.5).abs()
    return wrong.sort_values("confidence", ascending=False, ignore_index=True)


def data_summary(splits_dir="data/splits"):
    """Số ảnh theo split / lớp và số ảnh bị loại theo lý do. None nếu chưa chia."""
    splits_dir = Path(splits_dir)
    frames = {s: read_csv(splits_dir / f"{s}.csv") for s in SPLITS}
    if any(f is None for f in frames.values()):
        return None
    counts = pd.DataFrame(
        {
            "split": SPLITS,
            **{
                DISPLAY_NAMES[c]: [int((frames[s]["label"] == c).sum()) for s in SPLITS]
                for c in reversed(CLASSES)
            },
        }
    )
    removed = read_csv(splits_dir / "removed.csv")
    reasons = (
        removed["reason"].value_counts().rename_axis("reason").reset_index(name="images")
        if removed is not None
        else pd.DataFrame({"reason": [], "images": []})
    )
    reasons["reason"] = reasons["reason"].map(lambda r: REMOVAL_REASONS.get(r, r))
    kept = int(sum(len(f) for f in frames.values()))
    n_removed = int(reasons["images"].sum())
    relabeled = read_csv(splits_dir / "relabeled.csv")
    return {
        "splits": counts,
        "reasons": reasons,
        "kept": kept,
        "removed": n_removed,
        "raw": kept + n_removed,
        "frames": frames,
        "removed_rows": removed,
        "relabeled": 0 if relabeled is None else len(relabeled),
    }
