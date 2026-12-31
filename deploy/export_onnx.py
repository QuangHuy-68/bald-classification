"""Chuyển model Keras sang ONNX để chạy trên Vercel (không cần TensorFlow khi chạy web).

Chạy từ thư mục gốc dự án, trong môi trường có deploy/requirements-export.txt:
    python deploy/export_onnx.py                       # best_model và mobilenet_v2
    python deploy/export_onnx.py --models best_model

Kết quả trong deploy/onnx/:
    <tên>.onnx         model ONNX: input "image_0_255" (N, 224, 224, 3) pixel 0-255,
                       output P(bald) (N, 1), giống hệt quy ước của file .keras
    <tên>.source.json  sha256 của file .keras gốc và độ lệch đo được, để
                       deploy/build_vercel.py biết file ONNX có còn khớp model không

Ba chỗ phải xử lý vì tf2onnx / onnxruntime không hỗ trợ:
  1. Lớp augment (lật / xoay / phóng to ngẫu nhiên) chỉ dùng khi train -> thay bằng hàm
     trả lại ảnh y nguyên.
  2. ConvNeXt dùng Conv2D với số nhóm = số kênh; Keras chạy nó qua XLA trên CPU -> viết lại
     bằng tf.nn.depthwise_conv2d (cùng phép tính).
  3. GELU của TF dùng erfc -> viết lại bằng erf (cùng công thức).
Sau khi xuất, P(bald) của ONNX được so với Keras trên toàn bộ ảnh val + test; lệch quá
MAX_DIFF thì báo lỗi.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import keras  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
import tf2onnx  # noqa: E402
from onnx import numpy_helper  # noqa: E402

from src.data.dataset import IMG_SIZE, RAW_DIR, SPLITS_DIR, load_image  # noqa: E402

OUT_DIR = ROOT / "deploy" / "onnx"
MAX_DIFF = 1e-4
INPUT_NAME = "image_0_255"


def disable_augment(model):
    """Thay mọi lớp tên "augment" bằng hàm trả lại input. Trả về số lớp đã thay."""
    n = 0
    for layer in model._flatten_layers(include_self=False, recursive=True):
        if layer.name == "augment":
            layer.call = lambda inputs, training=None, mask=None: inputs
            n += 1
    return n


def patch_tf_ops_for_onnx():
    """Viết lại 2 phép của backend TensorFlow mà ONNX không đọc được (chỉ trong process này)."""
    import keras.src.backend.tensorflow.ops.nn as tfnn

    original_conv, original_gelu = tfnn.conv, tfnn.gelu

    def conv(inputs, kernel, strides=1, padding="valid", data_format=None, dilation_rate=1):
        fmt = data_format or keras.config.image_data_format()
        channels = inputs.shape[-1]
        depthwise = (fmt == "channels_last" and len(inputs.shape) == 4 and kernel.shape[-2] == 1
                     and channels not in (None, 1) and channels == kernel.shape[-1])
        if not depthwise:
            return original_conv(inputs, kernel, strides, padding, data_format, dilation_rate)
        s = tuple(strides) if isinstance(strides, (list, tuple)) else (strides, strides)
        d = tuple(dilation_rate) if isinstance(dilation_rate, (list, tuple)) else (dilation_rate,) * 2
        return tf.nn.depthwise_conv2d(inputs, tf.transpose(kernel, [0, 1, 3, 2]),
                                      strides=(1, *s, 1), padding=padding.upper(), dilations=d)

    def gelu(x, approximate=True):
        if approximate:
            return original_gelu(x, approximate=True)
        x = tf.convert_to_tensor(x)
        return 0.5 * x * (1.0 + tf.math.erf(x * 0.7071067811865476))

    tfnn.conv, tfnn.gelu = conv, gelu


def inference_fn(model):
    @tf.function(input_signature=[tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 3], tf.float32, name=INPUT_NAME)])
    def predict(x):
        return tf.identity(model(x, training=False), name="prob_bald")
    return predict


def bake_constants(onnx_path, fn):
    """Hằng số nằm ngoài đồ thị (mean / variance của lớp Normalization) bị tf2onnx biến thành
    input phụ: đưa chúng vào file ONNX dưới dạng hằng số."""
    cf = fn.get_concrete_function()
    values = {inner.name: outer.numpy() for outer, inner in zip(cf.captured_inputs, cf.graph.internal_captures)
              if outer.dtype != tf.resource}
    model = onnx.load(str(onnx_path))
    for inp in list(model.graph.input):
        if inp.name in values:
            model.graph.initializer.append(numpy_helper.from_array(values[inp.name], inp.name))
            model.graph.input.remove(inp)
    extra = [i.name for i in model.graph.input if i.name != INPUT_NAME]
    if extra:
        raise RuntimeError(f"File ONNX còn input lạ: {extra}")
    onnx.save(model, str(onnx_path))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_images():
    files = pd.concat([pd.read_csv(SPLITS_DIR / f"{s}.csv") for s in ("val", "test")])["filepath"]
    return np.stack([load_image(RAW_DIR / f) for f in files]).astype(np.float32)


def onnx_proba(path, x, batch=16):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, {INPUT_NAME: x[i:i + batch]})[0].reshape(-1)
                           for i in range(0, len(x), batch)])


def export(name, x, out_dir=OUT_DIR):
    keras_path = ROOT / "models" / f"{name}.keras"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{name}.onnx"

    model = keras.models.load_model(keras_path)
    p_keras = np.asarray(model.predict(x, batch_size=32, verbose=0)).reshape(-1)
    if not disable_augment(model):
        print(f"  {name}: không có lớp augment (vẫn xuất bình thường)")
    fn = inference_fn(model)

    start = time.time()
    tf2onnx.convert.from_function(fn, input_signature=fn.input_signature, opset=17, output_path=str(onnx_path))
    bake_constants(onnx_path, fn)
    diff = float(np.abs(p_keras - onnx_proba(onnx_path, x)).max())
    if diff > MAX_DIFF:
        raise RuntimeError(f"{name}: ONNX lệch Keras {diff:.2e} (> {MAX_DIFF}), không dùng được")

    (out_dir / f"{name}.source.json").write_text(json.dumps({
        "keras_file": keras_path.name, "keras_sha256": sha256(keras_path),
        "max_abs_diff": diff, "checked_images": len(x),
    }, indent=2), encoding="utf-8")
    print(f"  {name}: {onnx_path.stat().st_size / 1e6:.0f} MB, {time.time() - start:.0f} s, "
          f"lệch Keras tối đa {diff:.1e} trên {len(x)} ảnh val + test")
    return onnx_path


def main():
    p = argparse.ArgumentParser(description="Chuyển model Keras sang ONNX")
    p.add_argument("--models", nargs="+", default=["best_model", "mobilenet_v2"],
                   help="Tên file trong models/ (không có đuôi .keras)")
    args = p.parse_args()
    patch_tf_ops_for_onnx()
    print("Đọc ảnh val + test để kiểm tra...")
    x = check_images()
    for name in args.models:
        export(name, x)


if __name__ == "__main__":
    main()
