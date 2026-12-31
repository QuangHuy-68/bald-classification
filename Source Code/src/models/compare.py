"""So sánh các backbone để chọn model tốt nhất (KHÔNG dùng tập test).

Cách làm (nhanh, chạy được trên CPU):
  1. Mỗi backbone trích vector đặc trưng cho ảnh train + val
     (trung bình đặc trưng của ảnh gốc và ảnh lật ngang).
  2. Train logistic regression trên đặc trưng ("linear probe").
  3. Chấm điểm bằng cross-validation 5-fold x 3 lần trên train + val
     -> kết quả ổn định hơn nhiều so với chỉ nhìn ~110 ảnh val.
  4. Thêm cột "holdout": train trên train, chấm trên val.

Chạy từ thư mục gốc dự án:
    python -m src.models.compare
    python -m src.models.compare --backbones mobilenet_v2 convnext_tiny

Kết quả:
    outputs/reports/model_comparison.csv
    outputs/figures/model_comparison.png
    outputs/cache/features_<backbone>.npz   (đặc trưng đã trích, dùng lại cho lần sau)
"""
import argparse
import inspect
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset import RAW_DIR, SPLITS_DIR, load_split
from src.models.backbones import BACKBONES

SEED = 42


C_GRID = np.logspace(-4, 1, 11)


def make_probe():
    """Logistic regression, độ mạnh regularization được chọn bằng CV bên trong."""
    # sklearn >= 1.10 dùng `alphas` (= 1 / C), bản cũ hơn dùng `Cs`
    if "alphas" in inspect.signature(LogisticRegressionCV).parameters:
        grid = {"alphas": 1 / C_GRID}
    else:
        grid = {"Cs": C_GRID}
    return make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(cv=5, scoring="roc_auc", max_iter=5000, **grid),
    )


def extract_features(name, x, batch_size=32):
    """Đặc trưng = trung bình của ảnh gốc và ảnh lật ngang."""
    from src.models.backbones import build_feature_extractor

    model = build_feature_extractor(name)
    feats = []
    for i in range(0, len(x), batch_size):
        batch = x[i:i + batch_size].astype(np.float32)
        f1 = model.predict(batch, verbose=0)
        f2 = model.predict(batch[:, :, ::-1], verbose=0)
        feats.append((f1 + f2) / 2)
    return np.concatenate(feats), model.count_params()


def cached_features(name, paths, x, cache_dir):
    """Đặc trưng của các ảnh `paths`, lưu cache theo tên file.

    Chia lại dữ liệu không làm hỏng cache: chỉ ảnh chưa có mới phải tính.
    Trả về (feats theo đúng thứ tự paths, số tham số, giây / ảnh).
    """
    path = Path(cache_dir) / f"features_{name}.npz"
    store, n_params, sec = {}, 0, float("nan")
    if path.exists():
        data = np.load(path, allow_pickle=False)
        store = dict(zip(data["paths"].tolist(), data["feats"]))
        n_params, sec = int(data["n_params"]), float(data["sec"])
    missing = [k for k, p in enumerate(paths) if p not in store]
    if missing:
        print(f"[{name}] trích đặc trưng cho {len(missing)} ảnh...")
        t0 = time.perf_counter()
        new, n_params = extract_features(name, x[missing])
        sec = (time.perf_counter() - t0) / (2 * len(missing))
        store.update({paths[k]: f for k, f in zip(missing, new)})
        keys = sorted(store)
        np.savez_compressed(path, paths=np.array(keys), feats=np.stack([store[k] for k in keys]),
                            n_params=n_params, sec=sec)
    return np.stack([store[p] for p in paths]), n_params, sec


def score(y_true, prob):
    return {
        "auc": roc_auc_score(y_true, prob),
        "bacc": balanced_accuracy_score(y_true, prob >= 0.5),
        "acc": accuracy_score(y_true, prob >= 0.5),
    }


def evaluate_backbone(feats, y, is_train):
    """CV trên train+val và holdout train -> val."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    folds = []
    # Với lambda rất nhỏ trong lưới, lbfgs có thể chưa hội tụ hẳn: vô hại cho việc
    # so sánh (CV bên trong tự chọn lambda tốt), nên tắt cảnh báo cho gọn.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    for tr, te in cv.split(feats, y):
        probe = make_probe().fit(feats[tr], y[tr])
        folds.append(score(y[te], probe.predict_proba(feats[te])[:, 1]))
    folds = pd.DataFrame(folds)

    probe = make_probe().fit(feats[is_train], y[is_train])
    holdout = score(y[~is_train], probe.predict_proba(feats[~is_train])[:, 1])
    return {
        "cv_auc": folds["auc"].mean(), "cv_auc_std": folds["auc"].std(),
        "cv_bacc": folds["bacc"].mean(), "cv_bacc_std": folds["bacc"].std(),
        "cv_acc": folds["acc"].mean(),
        "val_auc": holdout["auc"], "val_bacc": holdout["bacc"], "val_acc": holdout["acc"],
    }


def plot_comparison(df, out_path):
    df = df.sort_values("cv_auc")
    fig = Figure(figsize=(7, 0.6 * len(df) + 1.5), layout="constrained")
    ax = fig.subplots()
    ax.barh(df["backbone"], df["cv_auc"], xerr=df["cv_auc_std"], color="#4C78A8", capsize=3)
    for i, (auc, bacc) in enumerate(zip(df["cv_auc"], df["cv_bacc"])):
        ax.text(auc + 0.005, i, f"AUC {auc:.3f} | bal.acc {bacc:.3f}", va="center", fontsize=8)
    ax.set_xlim(max(0.5, df["cv_auc"].min() - 0.08), 1.03)
    ax.set_xlabel("ROC-AUC (5-fold x 3 CV on train + val, linear probe)")
    ax.set_title("Backbone comparison")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)


def run_comparison(backbones=None, raw_dir=RAW_DIR, splits_dir=SPLITS_DIR, out_dir="outputs"):
    """So sánh các backbone, lưu bảng + biểu đồ. Trả về DataFrame xếp theo CV AUC.

    Đặc trưng được cache trong outputs/cache/ nên chạy lại rất nhanh.
    Dùng được từ dòng lệnh (main) và từ notebooks/03_train_keras.ipynb.
    """
    backbones = backbones or list(BACKBONES)
    out = Path(out_dir)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    print("Đang đọc ảnh train + val...")
    x_tr, y_tr, df_tr = load_split(Path(splits_dir) / "train.csv", raw_dir)
    x_va, y_va, df_va = load_split(Path(splits_dir) / "val.csv", raw_dir)
    x = np.concatenate([x_tr, x_va])
    y = np.concatenate([y_tr, y_va])
    paths = df_tr["filepath"].tolist() + df_va["filepath"].tolist()
    is_train = np.r_[np.ones(len(y_tr), bool), np.zeros(len(y_va), bool)]

    rows = []
    for name in backbones:
        feats, n_params, sec = cached_features(name, paths, x, cache)
        res = evaluate_backbone(feats, y, is_train)
        rows.append({"backbone": name, "params_M": n_params / 1e6,
                     "ms_per_image": sec * 1000, **res})
        print(f"[{name}] CV AUC {res['cv_auc']:.3f} ± {res['cv_auc_std']:.3f} | "
              f"CV bal.acc {res['cv_bacc']:.3f} | val AUC {res['val_auc']:.3f}")

    df = pd.DataFrame(rows).sort_values("cv_auc", ascending=False).reset_index(drop=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out / "reports" / "model_comparison.csv", index=False)
    plot_comparison(df, out / "figures" / "model_comparison.png")
    print(f"Đã lưu {out / 'reports' / 'model_comparison.csv'}")
    return df


def main():
    p = argparse.ArgumentParser(description="So sánh backbone (linear probe + CV)")
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p.add_argument("--out-dir", default="outputs")
    args = p.parse_args()
    df = run_comparison(args.backbones, args.raw_dir, args.splits_dir, args.out_dir)
    print("\n" + df[["backbone", "params_M", "cv_auc", "cv_auc_std", "cv_bacc",
                     "val_auc", "val_bacc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
