"""Chuyển model PyTorch (models/resnet18.pt) sang ONNX để chạy trên Vercel.

Chạy từ thư mục gốc dự án, trong môi trường có deploy/requirements-export-torch.txt:
    python deploy/export_onnx_torch.py                  # resnet18
    python deploy/export_onnx_torch.py --models resnet18

File ONNX dùng CÙNG quy ước với các model Keras đã xuất (deploy/export_onnx.py):
    input  "image_0_255"  (N, 224, 224, 3), pixel 0-255 từ load_image()
    output P(bald)        (N, 1)
Chuẩn hoá ImageNet và softmax được đưa vào trong file ONNX, nên app trên Vercel chạy mọi
model theo một cách. Sau khi xuất, P(bald) của ONNX được so với PyTorch trên toàn bộ ảnh
val + test; lệch quá MAX_DIFF thì báo lỗi.

Kết quả trong deploy/onnx/: <tên>.onnx và <tên>.source.json (sha256 của file .pt gốc).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.data.dataset import CLASSES, IMG_SIZE, RAW_DIR, SPLITS_DIR, load_image  # noqa: E402
from src.models.torch_models import IMAGENET_MEAN, IMAGENET_STD, load_checkpoint, predict_proba  # noqa: E402

OUT_DIR = ROOT / "deploy" / "onnx"
MAX_DIFF = 1e-4
INPUT_NAME = "image_0_255"   # phải giống deploy/vercel/app.py
OPSET = 17


class ProbBald(nn.Module):
    """Ảnh (N, H, W, 3) pixel 0-255 -> P(bald) (N, 1): làm đúng việc của to_tensor() + softmax."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.bald = CLASSES.index("bald")

    def forward(self, x):
        t = (x.permute(0, 3, 1, 2) / 255.0 - self.mean) / self.std
        return self.model(t).softmax(dim=1)[:, self.bald:self.bald + 1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_images():
    files = pd.concat([pd.read_csv(SPLITS_DIR / f"{s}.csv") for s in ("val", "test")])["filepath"]
    return np.stack([load_image(RAW_DIR / f) for f in files])


def to_onnx(module, onnx_path):
    dummy = torch.zeros(2, IMG_SIZE, IMG_SIZE, 3)
    try:   # bộ xuất cũ (TorchScript): 1 file, batch động
        torch.onnx.export(module, (dummy,), str(onnx_path), input_names=[INPUT_NAME], output_names=["p_bald"],
                          dynamic_axes={INPUT_NAME: {0: "n"}, "p_bald": {0: "n"}}, opset_version=OPSET,
                          dynamo=False)
    except Exception as err:  # bản PyTorch đã bỏ bộ xuất cũ -> dùng bộ xuất mới
        print(f"  bộ xuất TorchScript không dùng được ({type(err).__name__}), chuyển sang dynamo")
        batch = torch.export.Dim("n", min=1, max=64)
        prog = torch.onnx.export(module, (dummy,), input_names=[INPUT_NAME], output_names=["p_bald"],
                                 dynamic_shapes=({0: batch},), opset_version=OPSET, dynamo=True)
        prog.save(str(onnx_path))
    # gộp trọng số vào 1 file (app đọc model từ 1 file / 1 URL)
    onnx.save_model(onnx.load(str(onnx_path)), str(onnx_path), save_as_external_data=False)


def onnx_proba(path, x, batch=16):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, {INPUT_NAME: x[i:i + batch].astype(np.float32)})[0].reshape(-1)
                           for i in range(0, len(x), batch)])


def export(name, x, out_dir=OUT_DIR):
    pt_path = ROOT / "models" / f"{name}.pt"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{name}.onnx"

    model = load_checkpoint(pt_path)
    p_torch = predict_proba(model, x)
    start = time.time()
    with torch.no_grad():
        to_onnx(ProbBald(model).eval(), onnx_path)
    diff = float(np.abs(p_torch - onnx_proba(onnx_path, x)).max())
    if diff > MAX_DIFF:
        raise RuntimeError(f"{name}: ONNX lệch PyTorch {diff:.2e} (> {MAX_DIFF}), không dùng được")

    (out_dir / f"{name}.source.json").write_text(json.dumps({
        "source_file": pt_path.name, "source_sha256": sha256(pt_path),
        "max_abs_diff": diff, "checked_images": len(x),
    }, indent=2), encoding="utf-8")
    print(f"  {name}: {onnx_path.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f} s, "
          f"lệch PyTorch tối đa {diff:.1e} trên {len(x)} ảnh val + test")
    return onnx_path


def main():
    p = argparse.ArgumentParser(description="Chuyển model PyTorch (.pt) sang ONNX")
    p.add_argument("--models", nargs="+", default=["resnet18"],
                   help="Tên file trong models/ (không có đuôi .pt)")
    args = p.parse_args()
    print("Đọc ảnh val + test để kiểm tra...")
    x = check_images()
    for name in args.models:
        export(name, x)


if __name__ == "__main__":
    main()
