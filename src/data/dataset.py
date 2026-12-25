"""Đọc ảnh và file split. Dùng chung cho train, evaluate và app.

Mọi bước đều phải gọi load_image() ở đây để tiền xử lý luôn giống nhau.

Quy ước với model (models/*.keras):
  - Input : ảnh RGB IMG_SIZE x IMG_SIZE, giá trị pixel 0-255
            (phần chuẩn hoá nằm sẵn bên trong model)
  - Output: 1 giá trị sigmoid = xác suất lớp "notbald"
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

IMG_SIZE = 224
CLASSES = ("bald", "notbald")  # index 0 = bald, 1 = notbald
DISPLAY_NAMES = {"bald": "Bald", "notbald": "Not bald"}

RAW_DIR = Path("data/raw")
SPLITS_DIR = Path("data/splits")


def load_image(source, size=IMG_SIZE):
    """Đọc 1 ảnh và trả về mảng uint8 có shape (size, size, 3).

    source: đường dẫn file hoặc đối tượng file (ví dụ ảnh upload trong Streamlit).
    Xử lý được JPEG / PNG / WEBP / GIF và các chế độ màu RGB, RGBA, P, L.
    """
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im)  # xoay đúng chiều ảnh chụp từ điện thoại
        has_alpha = im.mode in ("RGBA", "LA") or (
            im.mode == "P" and "transparency" in im.info
        )
        if has_alpha:
            # Nền trong suốt -> nền trắng (convert thẳng sang RGB có thể ra nền đen)
            im = im.convert("RGBA")
            background = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(background, im)
        im = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_split(csv_path, raw_dir=RAW_DIR, size=IMG_SIZE):
    """Đọc toàn bộ ảnh của 1 tập (train / val / test).

    Trả về (x, y, df):
      x : uint8, shape (N, size, size, 3)
      y : int,   shape (N,)   0 = bald, 1 = notbald
      df: bảng của file CSV (cột filepath, label)
    """
    df = pd.read_csv(csv_path)
    unknown = set(df["label"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Nhãn không hợp lệ trong {csv_path}: {unknown}")
    x = np.stack([load_image(Path(raw_dir) / p, size) for p in df["filepath"]])
    y = df["label"].map(CLASSES.index).to_numpy(dtype=np.int64)
    return x, y, df


def predict_proba(model, x, batch_size=32):
    """Trả về xác suất notbald, shape (N,)."""
    prob = model.predict(np.asarray(x, dtype=np.float32), batch_size=batch_size, verbose=0)
    return np.asarray(prob, dtype=np.float64).reshape(-1)


def check_model_contract(model, size=IMG_SIZE):
    """Báo lỗi rõ ràng nếu model không đúng quy ước input / output."""
    in_shape = tuple(model.input_shape[1:])
    out_shape = tuple(model.output_shape[1:])
    if in_shape != (size, size, 3):
        raise ValueError(f"Model cần input {(size, size, 3)}, nhưng nhận {in_shape}")
    if out_shape != (1,):
        raise ValueError(
            f"Model cần output (1,) = xác suất notbald, nhưng có {out_shape}"
        )