"""Gộp nhiều model đã train thành 1 model: lấy trung bình P(bald) của từng model.

Model gộp vẫn đúng quy ước của dự án (input ảnh 224x224 pixel 0-255,
output 1 giá trị = P(bald)), nên evaluate.py và app dùng được ngay.

Chạy từ thư mục gốc dự án:
    python -m src.models.ensemble \
        --models models/convnext_tiny.keras models/efficientnet_v2_s.keras \
                 models/mobilenet_v2.keras \
        --out models/ensemble.keras
"""
import argparse
from pathlib import Path

import tensorflow as tf

from src.data.dataset import IMG_SIZE, check_model_contract

layers = tf.keras.layers


def build_ensemble(models, name="ensemble"):
    """Model mới: cùng 1 ảnh đưa vào mọi model, output = trung bình xác suất."""
    for m in models:
        check_model_contract(m)
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_0_255")
    probs = [m(inputs, training=False) for m in models]
    output = layers.Average(name="prob_bald")(probs)
    ensemble = tf.keras.Model(inputs, output, name=name)
    ensemble.trainable = False
    return ensemble


def main():
    p = argparse.ArgumentParser(description="Gộp model bằng trung bình xác suất")
    p.add_argument("--models", nargs="+", required=True, help="Các file .keras cần gộp")
    p.add_argument("--out", default="models/ensemble.keras")
    args = p.parse_args()
    if len(args.models) < 2:
        raise SystemExit("Cần ít nhất 2 model để gộp")

    models = [tf.keras.models.load_model(path) for path in args.models]
    ensemble = build_ensemble(models, name=Path(args.out).stem)
    ensemble.compile(loss="binary_crossentropy")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ensemble.save(args.out)
    print(f"Đã gộp {len(models)} model -> {args.out} "
          f"({ensemble.count_params() / 1e6:.1f}M tham số)")


if __name__ == "__main__":
    main()
