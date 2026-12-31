"""Đọc ảnh và file split. Dùng chung cho split, train, evaluate và app.

Mọi bước đều phải gọi load_image() ở đây để tiền xử lý luôn giống nhau.

Tiền xử lý (theo notebook của Tuyền):
  1. Xoay ảnh theo EXIF, chuyển sang RGB (nền trong suốt -> trắng).
  2. Thêm viền thành ảnh vuông, KHÔNG cắt và KHÔNG kéo giãn
     (cắt có thể mất đỉnh đầu, kéo giãn làm méo hình dạng đầu).
     Màu viền = màu trung bình của ImageNet.

Quy ước với model (models/*.keras):
  - Input : ảnh RGB IMG_SIZE x IMG_SIZE, giá trị pixel 0-255
            (phần chuẩn hoá nằm sẵn bên trong model)
  - Output: 1 giá trị sigmoid = xác suất lớp "bald" = P(bald)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:  # đọc được ảnh .heic / .heif chụp từ iPhone
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

IMG_SIZE = 224
CLASSES = ("notbald", "bald")  # index 0 = notbald, 1 = bald (lớp dương, giống notebook của Tuyền)
DISPLAY_NAMES = {"bald": "Bald", "notbald": "Not bald"}
PAD_COLOR = (124, 116, 104)  # trung bình ImageNet x 255, giống notebook của Tuyền

RAW_DIR = Path("data/raw")
SPLITS_DIR = Path("data/splits")


def open_rgb(source):
    """Mở ảnh, xoay đúng chiều theo EXIF và chuyển sang RGB.

    source: đường dẫn file hoặc đối tượng file (ví dụ ảnh upload trong Streamlit).
    Ảnh có nền trong suốt được đặt lên nền trắng (convert thẳng có thể ra nền đen).
    """
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im)
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (
            im.mode == "P" and "transparency" in im.info
        )
        if has_alpha:
            im = im.convert("RGBA")
            background = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(background, im)
        return im.convert("RGB")


def make_square(image, size=IMG_SIZE):
    """Thu nhỏ giữ nguyên tỉ lệ rồi thêm viền cho đủ size x size."""
    return ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR,
                        color=PAD_COLOR)


def load_image(source, size=IMG_SIZE):
    """Đọc 1 ảnh và trả về mảng uint8 có shape (size, size, 3).

    Xử lý được JPEG / PNG / WEBP / GIF / HEIC và các chế độ màu RGB, RGBA, P, L.
    """
    return np.asarray(make_square(open_rgb(source), size), dtype=np.uint8)


def load_split(csv_path, raw_dir=RAW_DIR, size=IMG_SIZE):
    """Đọc toàn bộ ảnh của 1 tập (train / val / test).

    Trả về (x, y, df):
      x : uint8, shape (N, size, size, 3)
      y : int,   shape (N,)   0 = notbald, 1 = bald
      df: bảng của file CSV (có cột filepath, label)
    """
    import pandas as pd  # chỉ cần ở đây; bản deploy (chỉ dự đoán) không phải cài pandas

    df = pd.read_csv(csv_path)
    unknown = set(df["label"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Nhãn không hợp lệ trong {csv_path}: {unknown}")
    x = np.stack([load_image(Path(raw_dir) / p, size) for p in df["filepath"]])
    y = df["label"].map(CLASSES.index).to_numpy(dtype=np.int64)
    return x, y, df


def predict_proba(model, x, batch_size=32):
    """Trả về P(bald), shape (N,)."""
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
            f"Model cần output (1,) = P(bald), nhưng có {out_shape}"
        )
