"""Train model phân loại bald / notbald từ một backbone đã huấn luyện sẵn.

Hai giai đoạn (chạy được trên CPU):
  1. HEAD      : backbone đứng yên. Trích đặc trưng train / val một lần rồi train lớp
                 Dense cuối trên đặc trưng -> vài giây.
  2. FINE-TUNE : mở khoá các lớp cuối của backbone, train toàn bộ với augmentation
                 (lật, xoay, phóng to, sáng / tương phản) và learning rate nhỏ.
                 Dừng sớm theo val_loss, lấy lại trọng số tốt nhất.
Cuối cùng giữ phiên bản (head hoặc fine-tune) có val loss thấp hơn.

Model lưu ra theo đúng quy ước của dự án:
  input  = ảnh RGB 224x224, pixel 0-255 (chuẩn hoá nằm trong model)
  output = 1 giá trị sigmoid = P(bald)

Chạy từ thư mục gốc dự án (sau khi chạy src.data.split và src.models.compare):
    python -m src.train --backbone mobilenet_v2
    python -m src.train --backbone convnext_tiny --unfreeze 0.15 --epochs 12
  hoặc mở notebooks/03_train_keras.ipynb (gọi train_backbone())

Kết quả:
    models/<tên>.keras             model
    outputs/reports/train_<tên>.json   tóm tắt (cấu hình, điểm val, thời gian)
    outputs/reports/train_<tên>_history.csv
    outputs/figures/train_<tên>_curves.png
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.figure import Figure
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score

from src.data.dataset import IMG_SIZE, RAW_DIR, SPLITS_DIR, load_split, predict_proba
from src.models.backbones import BACKBONES, build_backbone

layers = tf.keras.layers
SEED = 42


def parse_args():
    p = argparse.ArgumentParser(description="Train model bald / notbald")
    p.add_argument("--backbone", required=True, choices=list(BACKBONES))
    p.add_argument("--out", default=None, help="Mặc định: models/<backbone>.keras")
    p.add_argument("--unfreeze", type=float, default=0.3,
                   help="Tỉ lệ lớp cuối của backbone được mở khoá khi fine-tune (0-1)")
    p.add_argument("--epochs", type=int, default=25, help="Số epoch tối đa khi fine-tune")
    p.add_argument("--lr", type=float, default=3e-5, help="Learning rate khi fine-tune")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--out-dir", default="outputs")
    return p.parse_args()


def build_model(name):
    """Trả về (model đầy đủ, backbone, model trích đặc trưng, lớp Dense cuối)."""
    backbone, preprocess = build_backbone(name)
    backbone.trainable = False

    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(10 / 360, fill_mode="nearest"),
        layers.RandomZoom((-0.2, 0.0), fill_mode="nearest"),   # chỉ phóng to, tối đa 20%
        layers.RandomBrightness(0.2, value_range=(0, 255)),
        layers.RandomContrast(0.2, value_range=(0, 255)),
    ], name="augment")
    pooling = layers.GlobalAveragePooling2D(name="pool")
    dropout = layers.Dropout(0.3, name="dropout")
    head = layers.Dense(1, activation="sigmoid", name="prob_bald")

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_0_255")
    x = augment(inputs)
    for layer in preprocess:
        x = layer(x)
    feats = pooling(backbone(x, training=False))   # BatchNorm luôn ở chế độ suy luận
    model = tf.keras.Model(inputs, head(dropout(feats)), name=f"bald_{name}")

    # Model trích đặc trưng dùng chung backbone (không augmentation)
    f_in = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    f = f_in
    for layer in preprocess:
        f = layer(f)
    extractor = tf.keras.Model(f_in, pooling(backbone(f, training=False)))
    return model, backbone, extractor, head


def make_dataset(x, y, batch_size, shuffle):
    ds = tf.data.Dataset.from_tensor_slices((x, y.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(len(x), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(batch_size).map(lambda a, b: (tf.cast(a, tf.float32), b)).prefetch(2)


def val_scores(model, x, y):
    prob = predict_proba(model, x)
    return {"val_loss": float(log_loss(y, np.clip(prob, 1e-7, 1 - 1e-7))),
            "val_auc": float(roc_auc_score(y, prob)),
            "val_bacc@0.5": float(balanced_accuracy_score(y, prob >= 0.5))}


def train_head(extractor, head, x_tr, y_tr, x_va, y_va):
    """Giai đoạn 1: train Dense cuối trên đặc trưng đã trích (nhanh)."""
    f_tr = extractor.predict(x_tr.astype(np.float32), batch_size=32, verbose=0)
    f_va = extractor.predict(x_va.astype(np.float32), batch_size=32, verbose=0)
    probe_in = tf.keras.Input(shape=f_tr.shape[1:])
    probe = tf.keras.Model(probe_in, head(layers.Dropout(0.3)(probe_in)))
    probe.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])
    hist = probe.fit(f_tr, y_tr, validation_data=(f_va, y_va), epochs=300, batch_size=32,
                     verbose=0, callbacks=[tf.keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=20, restore_best_weights=True)])
    return pd.DataFrame(hist.history).assign(phase="head")


def unfreeze_top(backbone, fraction):
    """Mở khoá `fraction` lớp cuối của backbone (trừ BatchNormalization)."""
    backbone.trainable = True
    n_frozen = int(len(backbone.layers) * (1 - fraction))
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= n_frozen and not isinstance(layer, layers.BatchNormalization)
    return sum(int(np.prod(w.shape)) for w in backbone.trainable_weights)


def plot_history(hist, out_path, title):
    fig = Figure(figsize=(10, 3.6), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    ft = hist[hist["phase"] == "finetune"].reset_index(drop=True)
    epochs = np.arange(1, len(ft) + 1)
    ax1.plot(epochs, ft["loss"], label="train")
    ax1.plot(epochs, ft["val_loss"], label="validation")
    ax1.set_xlabel("fine-tuning epoch"); ax1.set_ylabel("loss"); ax1.legend()
    ax2.plot(epochs, ft["auc"], label="train")
    ax2.plot(epochs, ft["val_auc"], label="validation")
    ax2.set_xlabel("fine-tuning epoch"); ax2.set_ylabel("ROC-AUC"); ax2.legend()
    fig.suptitle(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)


def train_backbone(backbone, out=None, unfreeze=0.3, epochs=25, lr=3e-5, batch_size=16,
                   raw_dir=RAW_DIR, splits_dir=SPLITS_DIR, out_dir="outputs", verbose=2):
    """Train 1 model (head rồi fine-tune), lưu model + báo cáo. Trả về dict tóm tắt.

    Dùng được từ dòng lệnh (main) và từ notebooks/03_train_keras.ipynb.
    """
    tf.keras.utils.set_random_seed(SEED)
    out_model = Path(out or f"models/{backbone}.keras")
    out_dir = Path(out_dir)
    tag = out_model.stem

    print("Đang đọc ảnh train / val...")
    x_tr, y_tr, _ = load_split(Path(splits_dir) / "train.csv", raw_dir)
    x_va, y_va, _ = load_split(Path(splits_dir) / "val.csv", raw_dir)
    print(f"train {x_tr.shape}, val {x_va.shape}")

    model, base, extractor, head = build_model(backbone)
    t0 = time.perf_counter()

    # ---- Giai đoạn 1: head
    hist_head = train_head(extractor, head, x_tr, y_tr, x_va, y_va)
    after_head = val_scores(model, x_va, y_va)
    head_weights = model.get_weights()
    print(f"[head]      {after_head}")

    # ---- Giai đoạn 2: fine-tune
    n_trainable = unfreeze_top(base, unfreeze)
    model.compile(tf.keras.optimizers.Adam(lr), "binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc"), "accuracy"])
    print(f"[fine-tune] mở khoá {unfreeze:.0%} lớp cuối "
          f"({n_trainable / 1e6:.1f}M tham số), lr={lr}")
    hist = model.fit(
        make_dataset(x_tr, y_tr, batch_size, shuffle=True),
        validation_data=make_dataset(x_va, y_va, 32, shuffle=False),
        epochs=epochs, verbose=verbose,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                             restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3,
                                                 min_lr=1e-6, verbose=1),
        ])
    hist_ft = pd.DataFrame(hist.history).assign(phase="finetune")
    after_ft = val_scores(model, x_va, y_va)
    print(f"[fine-tune] {after_ft}")

    # ---- Giữ phiên bản có val loss thấp hơn
    chosen = "finetune"
    if after_head["val_loss"] < after_ft["val_loss"]:
        model.set_weights(head_weights)
        chosen = "head"
    final = val_scores(model, x_va, y_va)
    minutes = (time.perf_counter() - t0) / 60

    # Model lưu ra để suy luận: compile lại cho gọn (không cần optimizer khi load)
    for layer in model.layers:
        layer.trainable = False
    model.compile(loss="binary_crossentropy")
    out_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_model)

    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    history = pd.concat([hist_head, hist_ft], ignore_index=True)
    history.to_csv(out_dir / "reports" / f"train_{tag}_history.csv", index=False)
    plot_history(history, out_dir / "figures" / f"train_{tag}_curves.png",
                 f"{backbone} – fine-tuning")
    summary = {
        "backbone": backbone, "model_file": str(out_model), "chosen": chosen,
        "unfreeze": unfreeze, "lr": lr, "batch_size": batch_size,
        "finetune_epochs_run": int(len(hist_ft)),
        "params_M": round(model.count_params() / 1e6, 2),
        "val_after_head": after_head, "val_after_finetune": after_ft, "val_final": final,
        "train_minutes": round(minutes, 1),
    }
    (out_dir / "reports" / f"train_{tag}.json").write_text(json.dumps(summary, indent=2),
                                                         encoding="utf-8")
    print(f"\nChọn: {chosen} | val {final} | {minutes:.1f} phút")
    print(f"Đã lưu model: {out_model}")
    return summary


def main():
    args = parse_args()
    train_backbone(args.backbone, args.out, args.unfreeze, args.epochs, args.lr,
                   args.batch_size, args.raw_dir, args.splits_dir, args.out_dir)


if __name__ == "__main__":
    main()
