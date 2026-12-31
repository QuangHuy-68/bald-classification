"""Lọc ảnh trùng và chia dữ liệu bald / notbald thành train / val / test.

Cách lọc trùng (phát triển từ notebook của Tuyền):
  1. Tính phash 64 bit cho mọi ảnh.
  2. Hai ảnh là CÙNG MỘT ảnh (chỉ khác watermark, kích thước, viền...) nếu:
       - khoảng cách phash <= MAX_DISTANCE (6, giống notebook của Tuyền), HOẶC
       - khoảng cách phash <= CANDIDATE_DISTANCE (12) VÀ khoảng cách dhash 256 bit
         <= DHASH_MAX (58).
     Lớp kiểm tra thứ hai bắt thêm các bản sao có watermark khác nhiều mà ngưỡng 6
     bỏ sót, nhưng không gộp nhầm các ảnh stock khác nhau có bố cục giống nhau
     (ngưỡng được chọn bằng cách xem trực tiếp các cặp ở khoảng cách 8 và 10).
  3. Các ảnh nối với nhau được gom thành một nhóm (A giống B, B giống C -> cùng nhóm).
     Nhóm có cả 2 nhãn  -> bỏ hết (không biết nhãn nào đúng).
     Nhóm chỉ có 1 nhãn -> giữ ảnh có độ phân giải lớn nhất, bỏ các bản sao.
  4. Bỏ ảnh lạc đề / ảnh minh hoạ (từ notebook của Huế) theo điểm CLIP trong
     data/raw/clip_scores.csv (tính bằng src/data/screen.py). Một ảnh bị đánh dấu thì
     bỏ cả nhóm trùng của nó. Không có file điểm thì bỏ qua bước này.
  5. Chia stratified 70 / 15 / 15 với seed cố định.

Chạy từ thư mục gốc dự án:
    python -m src.data.split

Kết quả trong data/splits/:
    train.csv, val.csv, test.csv   cột filepath, label, original_name
    removed.csv                    ảnh bị bỏ, lý do (not_photo / duplicate /
                                   label_conflict) và ảnh được giữ thay thế
"""
import argparse
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.dataset import RAW_DIR, SPLITS_DIR, open_rgb
from src.data.screen import SCORE_COLS, flag_not_photo, load_scores

MAX_DISTANCE = 6          # phash 64 bit: chắc chắn là bản sao (giống notebook của Tuyền)
CANDIDATE_DISTANCE = 12   # phash 64 bit: có thể là bản sao -> kiểm tra thêm bằng dhash
DHASH_MAX = 58            # dhash 256 bit: xác nhận là bản sao
OUT_COLS = ["filepath", "label", "original_name"]


def parse_args():
    p = argparse.ArgumentParser(description="Lọc ảnh trùng và chia train/val/test")
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--metadata", default=None, help="Mặc định: <raw-dir>/metadata.csv")
    p.add_argument("--out-dir", default=str(SPLITS_DIR))
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-screen", action="store_true",
                   help="Không lọc ảnh lạc đề / minh hoạ bằng điểm CLIP")
    return p.parse_args()


# ---------------------------------------------------------------- hash
def phash_bits(path):
    """Perceptual hash của 1 ảnh dưới dạng mảng 64 phần tử 0/1."""
    return imagehash.phash(open_rgb(path)).hash.flatten().astype(np.uint8)


def compute_hashes(meta, raw_dir=RAW_DIR):
    """phash của mọi ảnh trong metadata, theo đúng thứ tự dòng. Shape (N, 64)."""
    return np.stack([phash_bits(Path(raw_dir) / p) for p in meta["filepath"]])


def hamming_matrix(bits):
    """Khoảng cách Hamming giữa mọi cặp hash. bits: (N, n_bits) gồm 0/1."""
    b = bits.astype(np.float32)
    return np.rint(b @ (1 - b).T + (1 - b) @ b.T).astype(np.int32)


# ---------------------------------------------------------------- tìm bản sao
def find_duplicate_pairs(meta, bits, raw_dir=RAW_DIR, max_distance=MAX_DISTANCE,
                         candidate_distance=CANDIDATE_DISTANCE, dhash_max=DHASH_MAX):
    """Danh sách cặp (i, j) được xem là cùng một ảnh, kèm lý do xác nhận.

    Trả về DataFrame cột i, j, phash, dhash, rule ("phash" hoặc "phash+dhash").
    """
    dist = hamming_matrix(bits)
    upper = np.triu(np.ones_like(dist, dtype=bool), k=1)
    sure = np.argwhere(upper & (dist <= max_distance))
    cand = np.argwhere(upper & (dist > max_distance) & (dist <= candidate_distance))

    rows = [(i, j, dist[i, j], np.nan, "phash") for i, j in sure]
    if len(cand):
        need = np.unique(cand)
        dh = {k: imagehash.dhash(open_rgb(Path(raw_dir) / meta["filepath"].iloc[k]), hash_size=16)
              for k in need}
        for i, j in cand:
            d = dh[i] - dh[j]
            if d <= dhash_max:
                rows.append((i, j, dist[i, j], d, "phash+dhash"))
    return pd.DataFrame(rows, columns=["i", "j", "phash", "dhash", "rule"])


def group_pairs(n, pairs):
    """Gom n ảnh thành nhóm từ danh sách cặp trùng (union-find, có tính bắc cầu)."""
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n)])


def group_near_duplicates(bits, max_distance=MAX_DISTANCE):
    """Gom nhóm chỉ dựa trên phash (không có bước xác nhận dhash)."""
    close = np.argwhere(np.triu(hamming_matrix(bits) <= max_distance, k=1))
    return group_pairs(len(bits), close)


def deduplicate(df, groups):
    """Mỗi nhóm giữ 1 ảnh (lớn nhất); bỏ nhóm có nhãn mâu thuẫn.

    df cần các cột filepath, label, width, height. Trả về (kept, removed).
    """
    df = df.assign(group=groups, area=df["width"] * df["height"])
    n_labels = df.groupby("group")["label"].transform("nunique")

    conflict = df[n_labels > 1].assign(reason="label_conflict", kept="")
    ok = df[n_labels == 1].sort_values(["area", "filepath"], ascending=[False, True])
    best = ok.groupby("group").head(1)
    kept_of_group = best.set_index("group")["filepath"]
    copies = ok.drop(best.index)
    copies = copies.assign(reason="duplicate", kept=copies["group"].map(kept_of_group))

    removed = pd.concat([conflict, copies]).sort_values("filepath")
    return best.sort_values("filepath"), removed


def check_no_duplicates(meta, kept, pairs):
    """Báo lỗi nếu còn cặp ảnh trùng nào mà cả hai ảnh đều được giữ."""
    kept_pos = set(meta.index.get_indexer(kept.index))
    left = [(i, j) for i, j in zip(pairs["i"], pairs["j"]) if i in kept_pos and j in kept_pos]
    assert not left, f"Vẫn còn {len(left)} cặp ảnh trùng sau khi lọc"


# ---------------------------------------------------------------- lọc ảnh không phải ảnh chụp
def not_photo_mask(meta, scores, groups=None):
    """True với ảnh lạc đề / minh hoạ theo điểm CLIP (scores = None -> tất cả False).

    Có groups: nếu 1 ảnh trong nhóm trùng bị đánh dấu thì cả nhóm bị đánh dấu,
    vì các bản sao là cùng một hình (bản sao có watermark có thể bị CLIP chấm thấp hơn).
    """
    if scores is None:
        return np.zeros(len(meta), dtype=bool)
    merged = meta[["filepath"]].merge(scores, on="filepath", how="left", validate="one_to_one")
    missing = merged[SCORE_COLS[0]].isna()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} ảnh chưa có điểm CLIP. "
                         "Chạy lại: python -m src.data.screen")
    flag = flag_not_photo(merged).to_numpy()
    if groups is not None:
        flag = pd.Series(flag).groupby(np.asarray(groups)).transform("any").to_numpy()
    return flag


# ---------------------------------------------------------------- chia và lưu
def split_train_val_test(kept, val_size=0.15, test_size=0.15, seed=42):
    """Chia stratified: tách test trước, sau đó tách val từ phần còn lại."""
    rest, test = train_test_split(
        kept, test_size=test_size, stratify=kept["label"], random_state=seed)
    train, val = train_test_split(
        rest, test_size=val_size / (1 - test_size), stratify=rest["label"], random_state=seed)
    return {"train": train, "val": val, "test": test}


def save_splits(splits, removed, out_dir=SPLITS_DIR):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.sort_values("filepath")[OUT_COLS].to_csv(out / f"{name}.csv", index=False)
    removed[OUT_COLS + ["reason", "kept"]].to_csv(out / "removed.csv", index=False)
    return out


def summary_table(splits):
    """Bảng số ảnh mỗi lớp trong từng tập."""
    rows = {name: part["label"].value_counts() for name, part in splits.items()}
    table = pd.DataFrame(rows).T.reindex(columns=["bald", "notbald"]).fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    return table


def run(raw_dir=RAW_DIR, metadata=None, out_dir=SPLITS_DIR, val_size=0.15, test_size=0.15,
        seed=42, screen=True):
    """Toàn bộ quy trình.

    Trả về dict gồm meta, bits, pairs, groups (đánh số theo dòng của meta), screened,
    not_photo (mask), kept, removed, splits.
    """
    raw_dir = Path(raw_dir)
    meta = pd.read_csv(metadata or raw_dir / "metadata.csv")
    bits = compute_hashes(meta, raw_dir)
    pairs = find_duplicate_pairs(meta, bits, raw_dir)
    groups = group_pairs(len(meta), zip(pairs["i"], pairs["j"]))

    scores = load_scores(raw_dir) if screen else None
    not_photo = not_photo_mask(meta, scores, groups)
    kept, removed = deduplicate(meta[~not_photo], groups[~not_photo])
    check_no_duplicates(meta, kept, pairs)
    removed = pd.concat([meta[not_photo].assign(reason="not_photo", kept=""), removed])
    removed = removed.sort_values("filepath")

    splits = split_train_val_test(kept, val_size, test_size, seed)
    save_splits(splits, removed, out_dir)
    return dict(meta=meta, bits=bits, pairs=pairs, groups=groups, screened=scores is not None,
                not_photo=not_photo, kept=kept, removed=removed, splits=splits)


def main():
    args = parse_args()
    print("Đang tính hash cho các ảnh...")
    r = run(args.raw_dir, args.metadata, args.out_dir, args.val_size, args.test_size, args.seed,
            screen=not args.no_screen)
    reasons = r["removed"]["reason"].value_counts()
    n_extra = int((r["pairs"]["rule"] == "phash+dhash").sum())
    if not r["screened"]:
        print("Không lọc bằng CLIP (thiếu data/raw/clip_scores.csv hoặc dùng --no-screen)")
    print(f"\nCặp ảnh trùng           : {len(r['pairs'])} ({n_extra} cặp nhờ bước xác nhận dhash)")
    print(f"Ảnh ban đầu             : {len(r['meta'])}")
    print(f"Bỏ ảnh lạc đề / minh hoạ: {reasons.get('not_photo', 0)}")
    print(f"Bỏ bản sao              : {reasons.get('duplicate', 0)}")
    print(f"Bỏ do nhãn mâu thuẫn    : {reasons.get('label_conflict', 0)}")
    print(f"Còn lại                 : {len(r['kept'])}\n")
    print(summary_table(r["splits"]).to_string())
    print(f"\nĐã lưu vào {args.out_dir}/  (không còn ảnh trùng giữa các tập)")


if __name__ == "__main__":
    main()
