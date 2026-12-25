"""Chia dữ liệu bald / notbald thành train / val / test.

- Bỏ các ảnh có nhãn mâu thuẫn (cùng nội dung nhưng nằm ở cả 2 lớp).
- Các ảnh trùng nội dung luôn nằm chung một tập để tránh rò rỉ dữ liệu.
- Chia theo tỉ lệ lớp (stratified), có seed cố định để chạy lại ra cùng kết quả.

Chạy từ thư mục gốc dự án:
    python -m src.data.split
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args():
    p = argparse.ArgumentParser(description="Chia train/val/test")
    p.add_argument("--metadata", default="data/raw/metadata.csv")
    p.add_argument("--out-dir", default="data/splits")
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.metadata)

    # 1. Bỏ ảnh có nhãn mâu thuẫn
    n_conflict = int(df["label_conflict"].sum())
    df = df[df["label_conflict"] == 0].copy()

    # 2. Mỗi md5 là một nhóm; chia theo nhóm để ảnh trùng không bị tách ra
    groups = df.groupby("md5")["label"].first().reset_index()

    # 3. Tách test trước, sau đó tách val từ phần còn lại
    rest, test_g = train_test_split(
        groups, test_size=args.test_size,
        stratify=groups["label"], random_state=args.seed,
    )
    val_ratio = args.val_size / (1 - args.test_size)
    train_g, val_g = train_test_split(
        rest, test_size=val_ratio,
        stratify=rest["label"], random_state=args.seed,
    )

    split_of = {}
    for name, g in (("train", train_g), ("val", val_g), ("test", test_g)):
        split_of.update(dict.fromkeys(g["md5"], name))
    df["split"] = df["md5"].map(split_of)

    # 4. Ghi file CSV
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["filepath", "label"]
    print(f"Bỏ {n_conflict} ảnh có nhãn mâu thuẫn\n")
    print(f"{'split':<6} {'bald':>5} {'notbald':>8} {'tổng':>6}")
    for name in ("train", "val", "test"):
        part = df[df["split"] == name].sort_values("filepath")
        part[cols].to_csv(out / f"{name}.csv", index=False)
        c = part["label"].value_counts()
        print(f"{name:<6} {c.get('bald', 0):>5} {c.get('notbald', 0):>8} {len(part):>6}")

    # 5. Kiểm tra không có ảnh trùng nằm ở 2 tập khác nhau
    leak = df.groupby("md5")["split"].nunique().gt(1).sum()
    assert leak == 0, f"Có {leak} nhóm ảnh trùng bị tách ra nhiều tập"
    print(f"\nĐã lưu vào {out}/  (không có rò rỉ giữa các tập)")


if __name__ == "__main__":
    main()
