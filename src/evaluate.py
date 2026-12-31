"""Đánh giá model trên 1 tập dữ liệu và lưu báo cáo, dự đoán, biểu đồ.

Mặc định đánh giá trên tập VAL. Tập TEST chỉ dùng 1 lần cho đánh giá cuối cùng,
không dùng để chọn model hay chỉnh ngưỡng.

Ngưỡng quyết định (P(bald) >= ngưỡng -> bald):
  - Chạy trên val : tự chọn ngưỡng có balanced accuracy cao nhất, lưu vào
                    models/<tên model>.threshold.json (app cũng đọc file này).
  - Chạy trên test: dùng ngưỡng đã lưu từ val. Không bao giờ chọn ngưỡng trên test.
  - --threshold X : dùng đúng ngưỡng X (không lưu).

Chạy từ thư mục gốc dự án (chạy val TRƯỚC test):
    python -m src.evaluate --model models/best_model.keras
    python -m src.evaluate --model models/best_model.keras --split test
    python -m src.evaluate --model models/resnet18.pt          # model PyTorch của Huế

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
    CLASSES, RAW_DIR, SPLITS_DIR, load_split,
)
from src.models.predictor import load_predictor, release
from src.utils.metrics import (
    compute_metrics, find_best_threshold, load_threshold, report_text, save_threshold,
    threshold_file, to_pred,
)
from src.utils.visualize import (
    plot_confusion_matrix, plot_misclassified, plot_prob_hist, plot_roc_curve,
)


def parse_args():
    p = argparse.ArgumentParser(description="Đánh giá model bald / notbald")
    p.add_argument("--model", required=True, help="File model .keras hoặc .pt")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--threshold", type=float, default=None,
                   help="Ngưỡng cố định (mặc định: tự chọn trên val / đọc file khi test)")
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def evaluate_model(model, split="val", threshold=None, raw_dir=RAW_DIR, splits_dir=SPLITS_DIR,
                   out_dir="outputs", batch_size=32):
    """Đánh giá 1 model trên 1 tập, lưu báo cáo / dự đoán / biểu đồ. Trả về dict metrics.

    Dùng được từ dòng lệnh (main) và từ notebooks/04_evaluate.ipynb.
    """
    model_path = Path(model)
    split_csv = Path(splits_dir) / f"{split}.csv"
    for path in (model_path, split_csv):
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")
    if split == "test":
        print("LƯU Ý: đang dùng tập TEST. Chỉ nên chạy cho lần đánh giá cuối cùng.\n")

    print(f"Model : {model_path}")
    predictor = load_predictor(model_path)

    print(f"Tập   : {split} ({split_csv})")
    x, y_true, df = load_split(split_csv, raw_dir)
    y_prob = predictor.predict_proba(x, batch_size)
    del predictor
    release()

    # --- Chọn ngưỡng ---
    if threshold is not None:
        source = "nhập tay"
    elif split == "val":
        threshold, val_bacc = find_best_threshold(y_true, y_prob)
        save_threshold(model_path, threshold, val_bacc)
        source = f"chọn trên val, đã lưu vào {threshold_file(model_path)}"
    else:
        threshold = load_threshold(model_path)
        if threshold is None:
            threshold, source = 0.5, "mặc định 0.5 (chưa chạy --split val để chọn ngưỡng)"
        else:
            source = f"đọc từ {threshold_file(model_path)}"
    
    metrics = compute_metrics(y_true, y_prob, threshold)
    metrics.update(model=str(model_path), split=split, threshold_source=source)
    report = report_text(y_true, y_prob, threshold)

    # --- Lưu kết quả ---
    out = Path(out_dir)
    tag = f"{model_path.stem}_{split}"
    for sub in ("reports", "predictions", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    (out / "reports" / f"{tag}_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "reports" / f"{tag}_report.txt").write_text(report, encoding="utf-8")

    y_pred = to_pred(y_prob, threshold)
    pd.DataFrame({
        "filepath": df["filepath"],
        "label": df["label"],
        "prob_bald": y_prob.round(6),
        "pred": [CLASSES[i] for i in y_pred],
        "correct": y_pred == y_true,
    }).to_csv(out / "predictions" / f"{tag}_predictions.csv", index=False)

    fig_dir = out / "figures"
    plot_confusion_matrix(metrics["confusion_matrix"], fig_dir / f"{tag}_confusion_matrix.png",
                          title=f"Confusion matrix ({split})")
    if metrics["roc_auc"] is not None:
        plot_roc_curve(y_true, y_prob, fig_dir / f"{tag}_roc_curve.png",
                       roc_auc=metrics["roc_auc"], title=f"ROC curve ({split})")
    plot_prob_hist(y_true, y_prob, fig_dir / f"{tag}_prob_hist.png", threshold)
    plot_misclassified(x, y_true, y_prob, fig_dir / f"{tag}_misclassified.png",
                       threshold, filenames=df["filepath"].tolist())

    # --- In tóm tắt ---
    auc = metrics["roc_auc"]
    print(f"\nSố ảnh       : {metrics['n_samples']}")
    print(f"Ngưỡng       : {threshold:.2f} ({source})")
    print(f"Accuracy     : {metrics['accuracy']:.4f}")
    print(f"Balanced acc : {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1     : {metrics['macro_f1']:.4f}")
    print(f"ROC-AUC      : {auc:.4f}" if auc is not None else "ROC-AUC      : không tính được")
    if split == "val" and source.startswith("chọn trên val"):
        print("(Ngưỡng được chọn trên chính tập val nên số liệu val hơi lạc quan;"
              " số liệu khách quan là kết quả trên tập test.)")
    print(f"\n{report}")
    print(f"Đã lưu kết quả vào {out}/ (tiền tố {tag}_)")
    return metrics


def main():
    args = parse_args()
    try:
        evaluate_model(args.model, args.split, args.threshold, args.raw_dir, args.splits_dir,
                       args.out_dir, args.batch_size)
    except FileNotFoundError as err:
        raise SystemExit(str(err))


if __name__ == "__main__":
    main()