"""Train một model TẠM để chạy thử phần đánh giá và app Streamlit.

Đây KHÔNG phải model chính thức (model chính do Huế làm: models/best_model.keras).
Model tạm theo đúng quy ước trong src/data/dataset.py:
  - Input : ảnh RGB 224x224, pixel 0-255 (chuẩn hoá nằm sẵn trong model)
  - Output: 1 giá trị sigmoid = xác suất notbald

Chạy từ thư mục gốc dự án (cần chạy src.data.split trước):
    python -m scripts.train_placeholder
"""
import argparse
from pathlib import Path

import tensorflow as tf

from src.data.dataset import IMG_SIZE, RAW_DIR, SPLITS_DIR, load_split


def build_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet",
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # 0..255 -> -1..1
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prob_notbald")(x)
    model = tf.keras.Model(inputs, outputs, name="placeholder_mobilenetv2")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    p = argparse.ArgumentParser(description="Train model tạm")
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--out", default="models/placeholder.keras")
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args()

    tf.keras.utils.set_random_seed(42)
    print("Đang đọc ảnh...")
    x_train, y_train, _ = load_split(Path(args.splits_dir) / "train.csv", args.raw_dir)
    x_val, y_val, _ = load_split(Path(args.splits_dir) / "val.csv", args.raw_dir)
    print(f"train {x_train.shape}, val {x_val.shape}")

    model = build_model()
    model.fit(x_train, y_train, validation_data=(x_val, y_val),
              epochs=args.epochs, batch_size=32)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"Đã lưu model tạm: {args.out}")


if __name__ == "__main__":
    main()