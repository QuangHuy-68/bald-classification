"""Kiểm tra phần lọc ảnh trùng trong src/data/split.py.  Chạy: python -m pytest"""
import numpy as np
import pandas as pd

import pytest

from src.data.split import (LABEL_FIXES, apply_fixes, deduplicate, group_near_duplicates,
                            group_pairs, hamming_matrix, load_fixes, not_photo_mask)


def bits_with_flips(base, flips):
    """Bản sao của base với `flips` bit đầu tiên bị đảo."""
    b = base.copy()
    b[:flips] = 1 - b[:flips]
    return b


BASE = np.zeros(64, dtype=np.uint8)
OTHER = np.ones(64, dtype=np.uint8)  # cách BASE 64 bit


def test_hamming_matrix():
    bits = np.stack([BASE, bits_with_flips(BASE, 3), OTHER])
    d = hamming_matrix(bits)
    assert d.tolist() == [[0, 3, 64], [3, 0, 61], [64, 61, 0]]


def test_groups_are_transitive():
    # A-B cách 4, B-C cách 4, A-C cách 8 (> 6) -> vẫn cùng 1 nhóm qua B
    a = BASE
    b = bits_with_flips(BASE, 4)
    c = b.copy()
    c[4:8] = 1
    bits = np.stack([a, b, c, OTHER])
    assert hamming_matrix(bits)[0, 2] == 8
    groups = group_near_duplicates(bits, max_distance=6)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_deduplicate_keeps_largest_and_drops_conflicts():
    df = pd.DataFrame({
        "filepath": ["bald/a.jpg", "bald/b.jpg", "notbald/c.jpg", "bald/d.jpg", "notbald/e.jpg"],
        "label":    ["bald",       "bald",       "notbald",       "bald",       "notbald"],
        "width":    [100,          300,          200,             100,          100],
        "height":   [100,          300,          200,             100,          100],
    })
    groups = np.array([0, 0, 2, 3, 3])  # a,b trùng; c riêng; d,e trùng nhưng khác nhãn
    kept, removed = deduplicate(df, groups)

    assert kept["filepath"].tolist() == ["bald/b.jpg", "notbald/c.jpg"]
    reasons = dict(zip(removed["filepath"], removed["reason"]))
    assert reasons == {"bald/a.jpg": "duplicate", "bald/d.jpg": "label_conflict",
                       "notbald/e.jpg": "label_conflict"}
    assert removed.set_index("filepath").loc["bald/a.jpg", "kept"] == "bald/b.jpg"


def test_group_pairs_union_find():
    # 0-1, 1-2 nối bắc cầu; 3-4 một nhóm riêng; 5 đứng một mình
    groups = group_pairs(6, [(0, 1), (2, 1), (4, 3)])
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] == groups[4]
    assert len({groups[0], groups[3], groups[5]}) == 3


def clip_scores(paths, illustration):
    n = len(paths)
    return pd.DataFrame({"filepath": paths, "hair_photo_probability": [0.0] * n,
                         "unrelated_probability": [0.0] * n,
                         "illustration_probability": illustration})


def test_not_photo_mask_removes_whole_duplicate_group():
    meta = pd.DataFrame({"filepath": ["a.jpg", "a_copy.jpg", "b.jpg", "c.jpg"]})
    # a.jpg là hình vẽ (0.95); bản sao có watermark chỉ được 0.5 -> vẫn phải bỏ cả nhóm
    scores = clip_scores(meta["filepath"], [0.95, 0.5, 0.89, 0.1])
    groups = np.array([0, 0, 2, 3])
    assert not_photo_mask(meta, scores).tolist() == [True, False, False, False]
    assert not_photo_mask(meta, scores, groups).tolist() == [True, True, False, False]
    assert not not_photo_mask(meta, None).any()   # không có file điểm -> không lọc


def test_not_photo_mask_requires_scores_for_every_image():
    meta = pd.DataFrame({"filepath": ["a.jpg", "new.jpg"]})
    with pytest.raises(ValueError, match="chưa có điểm CLIP"):
        not_photo_mask(meta, clip_scores(["a.jpg"], [0.1]))


# ---------------------------------------------------------------- sửa nhãn bằng tay
def make_splits():
    def part(names, label):
        return pd.DataFrame({"filepath": [f"{label}/{n}.jpg" for n in names], "label": label,
                             "original_name": [f"{n}.jpg" for n in names]})
    return {"train": pd.concat([part(["a", "b"], "bald"), part(["c"], "notbald")]),
            "val": part(["d"], "notbald"),
            "test": part(["e"], "bald")}


def write_fixes(tmp_path, rows):
    path = tmp_path / "fixes.csv"
    pd.DataFrame(rows, columns=["filepath", "action", "new_label", "note"]).to_csv(path, index=False)
    return path


def test_apply_fixes_relabels_and_removes_in_place(tmp_path):
    fixes = load_fixes(write_fixes(tmp_path, [
        ("bald/a.jpg", "relabel", "notbald", "full hair"),
        ("bald/e.jpg", "remove", "", "unclear"),
    ]))
    splits, removed, relabeled = apply_fixes(make_splits(), fixes)

    assert splits["train"].set_index("filepath")["label"].to_dict() == {
        "bald/a.jpg": "notbald", "bald/b.jpg": "bald", "notbald/c.jpg": "notbald"}
    assert splits["val"]["filepath"].tolist() == ["notbald/d.jpg"]   # không bị đụng tới
    assert splits["test"].empty                                     # ảnh bị bỏ, không chuyển tập
    assert removed["filepath"].tolist() == ["bald/e.jpg"]
    assert removed["reason"].tolist() == ["bad_label"]
    row = relabeled.iloc[0]
    assert (row["filepath"], row["old_label"], row["label"], row["split"]) == (
        "bald/a.jpg", "bald", "notbald", "train")


def test_apply_fixes_without_file_changes_nothing():
    splits, removed, relabeled = apply_fixes(make_splits(), None)
    assert sum(len(p) for p in splits.values()) == 5
    assert removed.empty and relabeled.empty


def test_apply_fixes_rejects_unknown_images(tmp_path):
    fixes = load_fixes(write_fixes(tmp_path, [("bald/zzz.jpg", "remove", "", "")]))
    with pytest.raises(ValueError, match="zzz"):
        apply_fixes(make_splits(), fixes)


@pytest.mark.parametrize("row", [("bald/a.jpg", "delete", "", ""),
                                 ("bald/a.jpg", "relabel", "Bald", "")])
def test_load_fixes_rejects_bad_values(tmp_path, row):
    with pytest.raises(ValueError):
        load_fixes(write_fixes(tmp_path, [row]))


def test_project_fix_file_is_valid():
    """File thật của dự án: đúng định dạng, mỗi ảnh xuất hiện một lần."""
    fixes = load_fixes(LABEL_FIXES)
    if fixes is None:
        pytest.skip("Không có data/label_fixes.csv")
    assert set(fixes["action"]) <= {"relabel", "remove"}
    assert fixes["filepath"].str.match(r"^(bald|notbald)/").all()
