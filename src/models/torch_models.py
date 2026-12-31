"""Model PyTorch (notebook train của Huế): tạo, lưu, đọc lại, dự đoán.

Notebook notebooks/02_train_resnet18.ipynb dùng các hàm này để train và lưu model;
src/models/predictor.py dùng chúng để evaluate, benchmark và app chạy được file .pt.

File .pt là một dict:
    arch        tên kiến trúc trong ARCHS (vd. "resnet18")
    classes     ["notbald", "bald"]  (phải khớp CLASSES -> output[:, 1] = P(bald))
    image_size  224
    state_dict  trọng số

Đầu vào của model giống hệt các model Keras: ảnh từ load_image() (RGB 224x224,
pixel 0-255). Phần chuẩn hoá ImageNet nằm trong to_tensor().
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

from src.data.dataset import CLASSES, IMG_SIZE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_resnet18(pretrained=True):
    """ResNet18 (ImageNet), lớp cuối thay bằng 2 output: notbald, bald."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


ARCHS = {"resnet18": build_resnet18}


def to_tensor(x):
    """Ảnh uint8 (N, H, W, 3) 0-255 -> tensor float (N, 3, H, W) đã chuẩn hoá ImageNet."""
    # np.array (bản sao) tránh cảnh báo của PyTorch với mảng chỉ-đọc
    t = torch.from_numpy(np.array(x, dtype=np.float32)).permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (t - mean) / std


@torch.no_grad()
def predict_proba(model, x, batch_size=32, device="cpu"):
    """P(bald) cho mảng ảnh uint8 (N, 224, 224, 3), shape (N,)."""
    model.eval()
    probs = []
    for start in range(0, len(x), batch_size):
        batch = to_tensor(x[start:start + batch_size]).to(device)
        probs.append(model(batch).softmax(dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs).astype(np.float64) if probs else np.zeros(0)


def save_checkpoint(model, path, arch="resnet18"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": arch, "classes": list(CLASSES), "image_size": IMG_SIZE,
                "state_dict": state}, path)
    return path


def load_checkpoint(path):
    """Đọc file .pt, kiểm tra đúng quy ước, trả về model (CPU, chế độ eval)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError("File .pt cần là dict có arch, classes, image_size, state_dict "
                         "(lưu bằng src.models.torch_models.save_checkpoint)")
    if ckpt.get("arch") not in ARCHS:
        raise ValueError(f"Kiến trúc không hỗ trợ: {ckpt.get('arch')}. Chọn trong {list(ARCHS)}")
    if list(ckpt.get("classes", [])) != list(CLASSES):
        raise ValueError(f"Thứ tự lớp phải là {list(CLASSES)}, nhưng là {ckpt.get('classes')}")
    if ckpt.get("image_size") != IMG_SIZE:
        raise ValueError(f"Model cần ảnh {IMG_SIZE}x{IMG_SIZE}, nhưng là {ckpt.get('image_size')}")
    model = ARCHS[ckpt["arch"]](pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
