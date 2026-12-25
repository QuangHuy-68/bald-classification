"""Đánh giá model trên 1 tập dữ liệu và lưu báo cáo, dự đoán, biểu đồ.

Mặc định đánh giá trên tập VAL. Tập TEST chỉ dùng 1 lần cho đánh giá cuối cùng
(task 10), không dùng để chọn model hay chỉnh ngưỡng.

Chạy từ thư mục gốc dự án:
    python -m src.evaluate --model models/placeholder.keras
    python -m src.evaluate --model models/best_model.keras --split test

Kết quả (tên file bắt đầu bằng <tên model>_<tập>):
    outputs/reports/      *_metrics.json, *_report.txt
    outputs/predictions/  *_predictions.csv
    outputs/figures/      *_confusion_matrix.png, *_roc_curve.png,
                          *_prob_hist.png, *_misclassified.png
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.dataset import (
    CLASSES, RAW_DIR, SPLITS_DIR, check_model_contract, load_split, predict_proba,
)
from src.utils.metrics import compute_metrics, report_text, to_pred
from src.utils.visualize import (
    plot_confusion_matrix, plot_misclassified, plot_prob_hist, plot_roc_curve,
)


def parse_args():
    p = argparse.ArgumentParser(description="Đánh giá model bald / notbald")
    p.add_argument("--model", required=True, help="Đường dẫn file .keras")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Ngưỡng xác suất notbald (mặc định 0.5)")
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    split_csv = Path(args.splits_dir) / f"{args.split}.csv"
    for path in (model_path, split_csv):
        if not path.exists():
            raise SystemExit(f"Không tìm thấy file: {path}")
    if args.split == "test":
        print("LƯU Ý: đang dùng tập TEST. Chỉ nên chạy cho lần đánh giá cuối cùng.\n")

    import tensorflow as tf  # import muộn để lệnh --help chạy nhanh

    print(f"Model : {model_path}")
    model = tf.keras.models.load_model(model_path)
    check_model_contract(model)

    print(f"Tập   : {args.split} ({split_csv})")
    x, y_true, df = load_split(split_csv, args.raw_dir)
    y_prob = predict_proba(model, x, args.batch_size)

    metrics = compute_metrics(y_true, y_prob, args.threshold)
    metrics.update(model=str(model_path), split=args.split)
    report = report_text(y_true, y_prob, args.threshold)

    # --- Lưu kết quả ---
    out = Path(args.out_dir)
    tag = f"{model_path.stem}_{args.split}"
    for sub in ("reports", "predictions", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    (out / "reports" / f"{tag}_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "reports" / f"{tag}_report.txt").write_text(report, encoding="utf-8")

    y_pred = to_pred(y_prob, args.threshold)
    pd.DataFrame({
        "filepath": df["filepath"],
        "label": df["label"],
        "prob_notbald": y_prob.round(6),
        "pred": [CLASSES[i] for i in y_pred],
        "correct": y_pred == y_true,
    }).to_csv(out / "predictions" / f"{tag}_predictions.csv", index=False)

    fig_dir = out / "figures"
    plot_confusion_matrix(metrics["confusion_matrix"], fig_dir / f"{tag}_confusion_matrix.png",
                          title=f"Confusion matrix ({args.split})")
    if metrics["roc_auc"] is not None:
        plot_roc_curve(y_true, y_prob, fig_dir / f"{tag}_roc_curve.png",
                       roc_auc=metrics["roc_auc"], title=f"ROC curve ({args.split})")
    plot_prob_hist(y_true, y_prob, fig_dir / f"{tag}_prob_hist.png", args.threshold)
    plot_misclassified(x, y_true, y_prob, fig_dir / f"{tag}_misclassified.png",
                       args.threshold, filenames=df["filepath"].tolist())

    # --- In tóm tắt ---
    auc = metrics["roc_auc"]
    print(f"\nSố ảnh    : {metrics['n_samples']}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Macro F1  : {metrics['macro_f1']:.4f}")
    print(f"ROC-AUC   : {auc:.4f}" if auc is not None else "ROC-AUC   : không tính được")
    print(f"\n{report}")
    print(f"Đã lưu kết quả vào {out}/ (tiền tố {tag}_)")


if __name__ == "__main__":
    main()