"""Các backbone đã huấn luyện sẵn trên ImageNet (keras.applications).

Mỗi backbone được bọc sao cho:
  input  = ảnh RGB 224x224, pixel 0-255  (đúng quy ước trong src/data/dataset.py)
  output = vector đặc trưng (global average pooling)
Phần chuẩn hoá riêng của từng backbone nằm BÊN TRONG model, nên app và
evaluate không cần biết model dùng backbone nào.
"""
import tensorflow as tf

from src.data.dataset import IMG_SIZE

layers = tf.keras.layers
apps = tf.keras.applications

# Chuẩn hoá kiểu PyTorch (DenseNet): (x/255 - mean) / std
_TORCH_MEAN = [0.485, 0.456, 0.406]
_TORCH_VAR = [0.229 ** 2, 0.224 ** 2, 0.225 ** 2]


def _scale_minus1_1():
    return [layers.Rescaling(1 / 127.5, offset=-1)]


def _torch_norm():
    return [layers.Rescaling(1 / 255.0),
            layers.Normalization(mean=_TORCH_MEAN, variance=_TORCH_VAR)]


# tên -> (hàm tạo backbone, các lớp chuẩn hoá đặt trước backbone)
# Các model có include_preprocessing=True tự chuẩn hoá từ ảnh 0-255.
BACKBONES = {
    "mobilenet_v2": (apps.MobileNetV2, _scale_minus1_1),
    "resnet50_v2": (apps.ResNet50V2, _scale_minus1_1),
    "densenet121": (apps.DenseNet121, _torch_norm),
    "efficientnet_v2_b0": (
        lambda **kw: apps.EfficientNetV2B0(include_preprocessing=True, **kw), list),
    "efficientnet_v2_s": (
        lambda **kw: apps.EfficientNetV2S(include_preprocessing=True, **kw), list),
    "convnext_tiny": (
        lambda **kw: apps.ConvNeXtTiny(include_preprocessing=True, **kw), list),
}


def build_backbone(name):
    """Trả về (backbone, preprocessing_layers). backbone chưa gồm pooling."""
    if name not in BACKBONES:
        raise ValueError(f"Backbone không hợp lệ: {name}. Chọn trong {list(BACKBONES)}")
    make, preprocess = BACKBONES[name]
    backbone = make(include_top=False, weights="imagenet",
                    input_shape=(IMG_SIZE, IMG_SIZE, 3))
    return backbone, preprocess()


def build_feature_extractor(name):
    """Model: ảnh 0-255 -> vector đặc trưng. Dùng để so sánh backbone."""
    backbone, preprocess = build_backbone(name)
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = inputs
    for layer in preprocess:
        x = layer(x)
    x = backbone(x, training=False)
    outputs = layers.GlobalAveragePooling2D()(x)
    return tf.keras.Model(inputs, outputs, name=f"{name}_features")
