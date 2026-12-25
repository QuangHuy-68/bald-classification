"""Kiểm tra src/data/dataset.py.  Chạy: python -m pytest"""
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.dataset import CLASSES, IMG_SIZE, load_image, load_split


def test_class_order_matches_model_output():
    # Model trả về xác suất notbald, nên notbald phải là index 1
    assert CLASSES == ("bald", "notbald")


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
    assert y.tolist() == [0, 1]
    assert len(df) == 2


def test_load_split_rejects_unknown_label(tmp_path):
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"filepath": ["x.jpg"], "label": ["hairy"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Nhãn không hợp lệ"):
        load_split(csv, raw_dir=tmp_path)