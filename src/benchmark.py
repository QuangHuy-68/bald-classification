"""Benchmark nhiều model trên cùng dữ liệu, cùng cách đo.

Với mỗi model:
  1. Dự đoán tập val, chọn ngưỡng trên val (giống src.evaluate).
  2. Tính điểm trên val, và trên test nếu có --test, với ĐÚNG ngưỡng đã chọn ở val.
  3. Đo kích thước file, số tham số, thời gian dự đoán 1 ảnh (batch 1, như trong app).

Model được chọn theo điểm VAL. Cột test chỉ để báo cáo, không dùng để chọn
(nếu chọn model theo test thì điểm test không còn khách quan).

Chạy từ thư mục gốc dự án:
    python -m src.benchmark --models models/*.keras models/*.pt
        -> lưu ngưỡng chọn trên val cạnh từng model và copy model đứng đầu thành
           models/best_model.<đuôi> (kèm ngưỡng), giống notebook 04
    python -m src.benchmark --models models/*.keras models/*.pt --test   # báo cáo cuối cùng
        -> chỉ thêm cột test, không ghi ngưỡng, không đổi best_model

Kết quả:
    outputs/reports/benchmark.csv
    outputs/figures/benchmark.png
"""
import argparse
import glob
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.data.dataset import RAW_DIR, SPLITS_DIR, load_split
from src.models.predictor import load_predictor, release
from src.utils.metrics import threshold_file
from src.utils.metrics import compute_metrics, find_best_threshold, save_threshold

# Màu theo thứ tự cố định (slot 1 = val, slot 2 = test)
COLORS = {"val": "#257de0", "test": "#f47230"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark các model bald / notbald")
    p.add_argument("--models", nargs="+", required=True, help="Các file model .keras / .pt")
    p.add_argument("--test", action="store_true",
                   help="Tính thêm điểm trên test (chỉ chạy khi đã chọn xong model)")
    p.add_argument("--latency-images", type=int, default=30,
                   help="Số ảnh dùng để đo thời gian dự đoán 1 ảnh")
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--out-dir", default="outputs")
    return p.parse_args()


def latency_ms(predictor, x, n):
    """Thời gian trung vị (ms) để dự đoán 1 ảnh, sau 3 lần chạy khởi động."""
    imgs = np.asarray(x[:n])
    for img in imgs[:3]:
        predictor.predict_proba(img[None])
    times = []
    for img in imgs:
        t0 = time.perf_counter()
        predictor.predict_proba(img[None])
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


def flat(prefix, m):
    return {f"{prefix}_acc": m["accuracy"], f"{prefix}_bacc": m["balanced_accuracy"],
            f"{prefix}_f1": m["macro_f1"], f"{prefix}_auc": m["roc_auc"]}


def plot_benchmark(df, out_path, with_test):
    """Trái: accuracy (val / test). Phải: thời gian dự đoán 1 ảnh. Hai trục riêng."""
    df = df.iloc[::-1].reset_index(drop=True)   # model tốt nhất nằm trên cùng
    ypos = np.arange(len(df))
    fig = Figure(figsize=(10, 0.55 * len(df) + 1.6), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 2]}, sharey=True)

    splits = ["val", "test"] if with_test else ["val"]
    offsets = {"val": 0.12, "test": -0.12} if with_test else {"val": 0.0}
    for split in splits:
        vals = df[f"{split}_acc"].to_numpy()
        ax1.hlines(ypos + offsets[split], 0.5, vals, color=GRID, lw=2, zorder=1)
        ax1.scatter(vals, ypos + offsets[split], s=64, color=COLORS[split],
                    edgecolor="white", linewidth=2, zorder=3, label=split)
        for v, y in zip(vals, ypos + offsets[split]):
            ax1.annotate(f"{v:.3f}", (v, y), xytext=(8, 0), textcoords="offset points",
                         va="center", fontsize=8, color=TEXT_2)
    ax1.set_xlim(0.5, 1.02)
    ax1.set_xlabel("accuracy (threshold chosen on val)", color=TEXT_2)
    ax1.set_yticks(ypos, df["model"])
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False,
               ncols=len(splits), borderaxespad=0.2)

    ax2.hlines(ypos, 0, df["ms_per_image"], color=COLORS["val"], lw=6, alpha=0.35)
    for v, y in zip(df["ms_per_image"], ypos):
        ax2.annotate(f"{v:.0f} ms · {df.loc[y, 'size_mb']:.0f} MB", (v, y), xytext=(6, 0),
                     textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
    ax2.set_xlim(0, df["ms_per_image"].max() * 1.6)
    ax2.set_xlabel("CPU time per image (batch 1) · file size", color=TEXT_2)

    for ax in (ax1, ax2):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT_2)
    fig.suptitle("Model benchmark – bald vs. notbald", color=TEXT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)


# Quy tắc chọn model: ROC-AUC trên val cao nhất, hoà thì balanced accuracy trên val.
# AUC dùng toàn bộ xác suất và không phụ thuộc ngưỡng. Balanced accuracy trên val được
# tính tại ngưỡng chọn trên CHÍNH tập val (~110 ảnh), nên vừa lạc quan vừa nhiễu:
# chênh 0.009 = 1 ảnh. (Quy tắc cũ xếp theo balanced accuracy trước: xem README.)
RANK_BY = ["val_auc", "val_bacc"]


def run_benchmark(models, test=False, raw_dir=RAW_DIR, splits_dir=SPLITS_DIR, out_dir="outputs",
                  latency_images=30, save_thresholds=False):
    """Benchmark các model. Trả về DataFrame đã xếp hạng theo RANK_BY (dòng đầu = model chọn).

    save_thresholds=True: lưu ngưỡng chọn trên val cạnh từng model (giống src.evaluate trên
    val), để app dùng được ngay mà không phải nạp lại model.

    Dùng được từ dòng lệnh (main) và từ notebooks/04_evaluate.ipynb.
    """
    splits_dir = Path(splits_dir)
    print("Đang đọc ảnh val" + (" + test" if test else "") + "...")
    x_va, y_va, _ = load_split(splits_dir / "val.csv", raw_dir)
    if test:
        x_te, y_te, _ = load_split(splits_dir / "test.csv", raw_dir)

    rows = []
    for path in map(Path, models):
        predictor = load_predictor(path)
        p_va = predictor.predict_proba(x_va)
        threshold, val_score = find_best_threshold(y_va, p_va)
        if save_thresholds:
            save_threshold(path, threshold, val_score)
        row = {"model": path.stem, "file": path.name, "framework": predictor.framework,
               "params_M": predictor.n_params / 1e6,
               "size_mb": path.stat().st_size / 2**20, "threshold": threshold,
               **flat("val", compute_metrics(y_va, p_va, threshold))}
        if test:
            row.update(flat("test", compute_metrics(y_te, predictor.predict_proba(x_te), threshold)))
        row["ms_per_image"] = latency_ms(predictor, x_va, latency_images)
        rows.append(row)
        print(f"[{path.stem}] val acc {row['val_acc']:.3f} | val AUC {row['val_auc']:.3f}"
              + (f" | test acc {row['test_acc']:.3f} | test AUC {row['test_auc']:.3f}"
                 if test else "")
              + f" | {row['ms_per_image']:.0f} ms/ảnh")
        del predictor
        release()

    df = pd.DataFrame(rows).sort_values(RANK_BY, ascending=False).reset_index(drop=True)
    out = Path(out_dir)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out / "reports" / "benchmark.csv", index=False)
    plot_benchmark(df, out / "figures" / "benchmark.png", test)
    print(f"Đã lưu {out / 'reports' / 'benchmark.csv'} và {out / 'figures' / 'benchmark.png'}")
    return df


def promote_best(df, paths):
    """Copy model đứng đầu bảng (theo val) thành best_model.<đuôi> cùng thư mục, kèm ngưỡng.

    Xoá best_model.* cũ trước (có thể khác định dạng). Trả về đường dẫn best_model mới.
    """
    chosen = next(Path(p) for p in paths if Path(p).name == df["file"].iloc[0])
    for old in chosen.parent.glob("best_model.*"):
        old.unlink()
    best = chosen.with_name(f"best_model{chosen.suffix}")
    shutil.copyfile(chosen, best)
    if threshold_file(chosen).exists():
        shutil.copyfile(threshold_file(chosen), threshold_file(best))
    return best


def expand_models(patterns):
    """Mở rộng mẫu như models/*.keras (PowerShell không tự làm), bỏ best_model.* (bản sao)."""
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]
        paths += [Path(m) for m in matches if Path(m).stem != "best_model" or m == pattern]
    if not paths:
        raise SystemExit(f"Không tìm thấy model nào khớp: {patterns}")
    return list(dict.fromkeys(paths))


def main():
    args = parse_args()
    paths = expand_models(args.models)
    df = run_benchmark(paths, args.test, args.raw_dir, args.splits_dir, args.out_dir,
                       args.latency_images, save_thresholds=not args.test)
    cols = ["model", "framework", "params_M", "size_mb", "ms_per_image", "threshold",
            "val_acc", "val_bacc", "val_auc"]
    if args.test:
        cols += ["test_acc", "test_bacc", "test_f1", "test_auc"]
    print("\n" + df[cols].round(3).to_string(index=False))
    print(f"\nModel được chọn (theo {' > '.join(RANK_BY)}): {df['file'].iloc[0]}")
    if not args.test:
        print(f"Đã copy thành {promote_best(df, paths)} (kèm ngưỡng)")


if __name__ == "__main__":
    main()
