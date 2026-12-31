"""Kiểm tra model gộp trong src/models/ensemble.py.  Chạy: python -m pytest"""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.data.dataset import IMG_SIZE, check_model_contract, predict_proba  # noqa: E402
from src.models.ensemble import build_ensemble  # noqa: E402
from src.models.predictor import list_models, load_predictor  # noqa: E402


def tiny_model(seed, name):
    """Model rất nhỏ nhưng đúng quy ước: ảnh 224x224x3 -> 1 xác suất."""
    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Rescaling(1 / 255.0)(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, out, name=name)


def test_ensemble_averages_probabilities(tmp_path):
    a, b = tiny_model(1, "a"), tiny_model(2, "b")
    ens = build_ensemble([a, b])
    check_model_contract(ens)

    x = np.random.default_rng(0).integers(0, 256, (4, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    expected = (predict_proba(a, x) + predict_proba(b, x)) / 2
    np.testing.assert_allclose(predict_proba(ens, x), expected, rtol=1e-5)

    # Lưu rồi đọc lại vẫn cho cùng kết quả
    path = tmp_path / "ens.keras"
    ens.save(path)
    loaded = tf.keras.models.load_model(path)
    np.testing.assert_allclose(predict_proba(loaded, x), expected, rtol=1e-5)


def test_ensemble_rejects_wrong_contract():
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    two_outputs = tf.keras.Model(
        inputs, tf.keras.layers.Dense(2)(tf.keras.layers.GlobalAveragePooling2D()(inputs)))
    with pytest.raises(ValueError):
        build_ensemble([tiny_model(1, "a"), two_outputs])


def random_images(n=3, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)


def test_keras_predictor(tmp_path):
    model = tiny_model(3, "tiny")
    path = tmp_path / "tiny.keras"
    model.save(path)
    predictor = load_predictor(path)
    x = random_images()
    np.testing.assert_allclose(predictor.predict_proba(x), predict_proba(model, x), rtol=1e-5)
    assert predictor.framework == "keras" and predictor.n_params == model.count_params()


def test_torch_checkpoint_roundtrip(tmp_path):
    pytest.importorskip("torchvision")
    import torch

    from src.models import torch_models as T

    torch.manual_seed(0)
    model = T.build_resnet18(pretrained=False).eval()
    path = T.save_checkpoint(model, tmp_path / "resnet18.pt")
    predictor = load_predictor(path)
    x = random_images()
    p = predictor.predict_proba(x)
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()
    np.testing.assert_allclose(p, T.predict_proba(model, x), rtol=1e-5)

    # Chuẩn hoá trong to_tensor() phải giống transforms của notebook
    from PIL import Image
    from torchvision import transforms
    tf_ = transforms.Compose([transforms.ToTensor(),
                              transforms.Normalize(T.IMAGENET_MEAN, T.IMAGENET_STD)])
    torch.testing.assert_close(T.to_tensor(x[:1])[0], tf_(Image.fromarray(x[0])))


def test_torch_checkpoint_rejects_wrong_class_order(tmp_path):
    pytest.importorskip("torchvision")
    import torch

    from src.models import torch_models as T

    path = tmp_path / "bad.pt"
    torch.save({"arch": "resnet18", "classes": ["bald", "notbald"], "image_size": IMG_SIZE,
                "state_dict": T.build_resnet18(pretrained=False).state_dict()}, path)
    with pytest.raises(ValueError, match="Thứ tự lớp"):
        T.load_checkpoint(path)


def test_list_models_puts_preferred_first(tmp_path):
    for name in ("a.keras", "best_model.keras", "notes.txt", "a.threshold.json"):
        (tmp_path / name).write_text("x")
    assert [p.name for p in list_models(tmp_path)] == ["best_model.keras", "a.keras"]
    assert list_models(tmp_path / "missing") == []
