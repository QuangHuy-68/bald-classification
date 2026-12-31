"""Kiểm tra src/data/dataset.py.  Chạy: python -m pytest"""
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.dataset import CLASSES, IMG_SIZE, PAD_COLOR, load_image, load_split


def test_class_order_matches_model_output():
    # Model trả về P(bald), nên bald phải là index 1
    assert CLASSES == ("notbald", "bald")


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "GIF"])
def test_load_image_any_format_and_mode(tmp_path, fmt, mode):
    if fmt == "JPEG" and mode in ("RGBA", "P"):
        pytest.skip("JPEG không lưu được chế độ màu này")
    path = tmp_path / f"img.{fmt.lower()}"
    Image.new(mode, (300, 120)).save(path, format=fmt)
    x = load_image(path)
    assert x.shape == (IMG_SIZE, IMG_SIZE, 3)
    assert x.dtype == np.uint8


def test_transparent_background_becomes_white(tmp_path):
    path = tmp_path / "transparent.png"
    Image.new("RGBA", (50, 50), (255, 0, 0, 0)).save(path)
    assert (load_image(path) == 255).all()


def test_load_image_from_file_object():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="PNG")
    buf.seek(0)
    x = load_image(buf, size=32)
    assert x.shape == (32, 32, 3)
    assert tuple(x[0, 0]) == (10, 20, 30)


def test_wide_image_is_padded_not_stretched(tmp_path):
    # Ảnh ngang 200x100 màu đỏ -> ảnh vuông: giữa là ảnh đỏ, trên và dưới là viền xám
    path = tmp_path / "wide.png"
    Image.new("RGB", (200, 100), (255, 0, 0)).save(path)
    x = load_image(path, size=100)
    assert tuple(x[0, 50]) == PAD_COLOR       # viền trên
    assert tuple(x[-1, 50]) == PAD_COLOR      # viền dưới
    assert tuple(x[50, 50]) == (255, 0, 0)    # nội dung ở giữa
    assert tuple(x[50, 0]) == (255, 0, 0)     # không có viền hai bên


def test_exif_rotation_is_applied(tmp_path):
    # Ảnh ngang 200x100 có EXIF "xoay 90 độ" -> sau khi đọc phải là ảnh dọc,
    # nên viền nằm ở hai bên trái / phải
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: xoay 90 độ theo chiều kim đồng hồ
    Image.new("RGB", (200, 100), (0, 0, 255)).save(path, exif=exif)
    x = load_image(path, size=100)
    assert tuple(x[50, 0]) == PAD_COLOR
    assert x[50, 50, 2] > 200 and x[50, 50, 0] < 50


def test_load_split(tmp_path):
    for label in CLASSES:
        (tmp_path / label).mkdir()
        Image.new("RGB", (80, 80)).save(tmp_path / label / f"{label}_0001.jpg")
    csv = tmp_path / "split.csv"
    pd.DataFrame({
        "filepath": ["bald/bald_0001.jpg", "notbald/notbald_0001.jpg"],
        "label": ["bald", "notbald"],
    }).to_csv(csv, index=False)

    x, y, df = load_split(csv, raw_dir=tmp_path, size=64)
    assert x.shape == (2, 64, 64, 3)
    assert y.tolist() == [1, 0]  # bald = 1, notbald = 0
    assert len(df) == 2


def test_load_split_rejects_unknown_label(tmp_path):
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"filepath": ["x.jpg"], "label": ["hairy"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Nhãn không hợp lệ"):
        load_split(csv, raw_dir=tmp_path)