"""Đọc model đã train với cùng một giao diện, dù là Keras (.keras) hay PyTorch (.pt).

    predictor = load_predictor("models/best_model.keras")   # hoặc models/resnet18.pt
    p_bald = predictor.predict_proba(x)    # x: ảnh từ load_image(), shape (N, 224, 224, 3)

evaluate.py, benchmark.py và app chỉ dùng giao diện này, nên thêm model của framework
nào cũng không phải sửa các file đó. TensorFlow / PyTorch chỉ được import khi cần.
"""
import gc
import sys
from pathlib import Path

import numpy as np

MODEL_SUFFIXES = (".keras", ".pt")


class KerasPredictor:
    framework = "keras"

    def __init__(self, path):
        import tensorflow as tf

        from src.data.dataset import check_model_contract

        self.path = Path(path)
        self.model = tf.keras.models.load_model(self.path)
        check_model_contract(self.model)
        self.n_params = self.model.count_params()

    def predict_proba(self, x, batch_size=32):
        x = np.asarray(x, dtype=np.float32)
        if len(x) <= batch_size:   # ít ảnh (app): nhanh hơn model.predict
            prob = self.model.predict_on_batch(x)
        else:
            prob = self.model.predict(x, batch_size=batch_size, verbose=0)
        return np.asarray(prob, dtype=np.float64).reshape(-1)


class TorchPredictor:
    framework = "pytorch"

    def __init__(self, path):
        from src.models.torch_models import load_checkpoint

        self.path = Path(path)
        self.model = load_checkpoint(self.path)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def predict_proba(self, x, batch_size=32):
        from src.models.torch_models import predict_proba

        return predict_proba(self.model, x, batch_size)


def release():
    """Giải phóng bộ nhớ sau khi dùng xong 1 model.

    TensorFlow không tự trả RAM khi model bị xoá; nạp nhiều model lớn liên tiếp trong cùng
    một process (notebook, benchmark) có thể làm hết RAM và máy chậm như bị treo.
    """
    if "tensorflow" in sys.modules:
        sys.modules["tensorflow"].keras.backend.clear_session()
    gc.collect()


def torch_available():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        return False
    return True


def load_predictor(path):
    path = Path(path)
    if path.suffix == ".keras":
        return KerasPredictor(path)
    if path.suffix == ".pt":
        if not torch_available():
            raise ImportError("Cần cài PyTorch để dùng model .pt: "
                              "pip install -r requirements-torch.txt")
        return TorchPredictor(path)
    raise ValueError(f"Không hỗ trợ file model {path.name}. Dùng {MODEL_SUFFIXES}")


def list_models(models_dir, preferred="best_model"):
    """Các file model trong thư mục (bỏ .pt nếu chưa cài PyTorch).

    File có tên `preferred` (best_model.keras hoặc best_model.pt) được xếp lên đầu.
    """
    if not Path(models_dir).is_dir():
        return []
    suffixes = MODEL_SUFFIXES if torch_available() else (".keras",)
    found = sorted(p for p in Path(models_dir).iterdir() if p.suffix in suffixes)
    return sorted(found, key=lambda p: p.stem != preferred)
