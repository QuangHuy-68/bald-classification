"""Đóng gói web dashboard vào deploy/vercel_build/ để deploy lên Vercel.

Chạy từ thư mục gốc dự án, SAU khi đã train, đánh giá, chạy deploy/export_onnx.py (model Keras)
và deploy/export_onnx_torch.py (ResNet18), rồi đưa các file .onnx lớn lên một model repo:
    python deploy/build_vercel.py --model-base-url https://huggingface.co/<tên>/<repo>/resolve/main
rồi deploy:
    cd deploy/vercel_build
    vercel deploy --prod

Nội dung thư mục tạo ra (Vercel gói miễn phí nhận tối đa 100 MB):
    app.py, requirements.txt, vercel.json, .python-version   từ deploy/vercel/
    src/data/dataset.py      tiền xử lý ảnh, dùng chung với lúc train
    models/<nhỏ>.onnx        model đi kèm (MobileNetV2, 9 MB)
    site_data/               số liệu tính sẵn bằng chính src/api.py + danh sách model
    public/                  trang web (web/) + ảnh thu nhỏ thumbs/<cỡ>/<ảnh>
Các model lớn (best_model 201 MB, efficientnet_v2_s 81 MB, resnet18 45 MB, convnext_tiny 112 MB)
không nằm trong thư mục: app tải <--model-base-url>/<tên>.onnx ở lần đầu model đó được chọn.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from src.data.dataset import RAW_DIR, SPLITS_DIR, open_rgb  # noqa: E402

TEMPLATE = ROOT / "deploy" / "vercel"
ONNX_DIR = ROOT / "deploy" / "onnx"
OUT = ROOT / "deploy" / "vercel_build"
LIMIT_MB = 100           # Vercel Hobby: tổng dung lượng upload
# Thứ tự = thứ tự trong ô chọn model (giống bảng benchmark). True = đi kèm function, False = tải từ URL
MODELS = [("best_model", False), ("efficientnet_v2_s", False), ("resnet18", False),
          ("mobilenet_v2", True), ("convnext_tiny", False)]
SPLITS = ("train", "val", "test")
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP", ".gif": "GIF"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_onnx(name):
    """File ONNX phải được xuất từ đúng file .keras / .pt hiện tại (không dùng nhầm model cũ)."""
    onnx_path, info_path = ONNX_DIR / f"{name}.onnx", ONNX_DIR / f"{name}.source.json"
    script = "export_onnx_torch.py" if (ROOT / "models" / f"{name}.pt").exists() else "export_onnx.py"
    if not onnx_path.exists() or not info_path.exists():
        raise SystemExit(f"Chưa có {onnx_path.relative_to(ROOT)}. Chạy: python deploy/{script} --models {name}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    source = info.get("source_file") or info["keras_file"]
    expected = info.get("source_sha256") or info["keras_sha256"]
    if expected != sha256(ROOT / "models" / source):
        raise SystemExit(f"{onnx_path.name} được xuất từ một bản models/{source} cũ hơn. "
                         f"Chạy lại: python deploy/{script} --models {name}")
    return onnx_path


def threshold(name):
    return json.loads((ROOT / "models" / f"{name}.threshold.json").read_text(encoding="utf-8"))["threshold"]


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def site_data(out):
    """Gọi các endpoint của src/api.py một lần và lưu kết quả thành JSON."""
    from fastapi.testclient import TestClient

    from src.api import app

    client = TestClient(app)

    def save(rel, url):
        r = client.get(url)
        r.raise_for_status()
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(r.json(), ensure_ascii=False), encoding="utf-8")
        return r.json()

    results = save("results.json", "/api/results")
    data = save("data.json", "/api/data")
    for t in results["trained"]:
        save(f"history/{t['model']}.json", f"/api/history/{t['model']}")
    splits = {s: [{"filepath": r["filepath"], "label": r["label"]} for r in read_rows(SPLITS_DIR / f"{s}.csv")]
              for s in SPLITS}
    (out / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    return splits, data


def thumbnails(public, splits, data):
    """Ảnh thu nhỏ đúng cỡ mà trang web dùng: 320 cho mọi ảnh, thêm 160 / 640 cho ảnh test
    (trang Try). Giữ nguyên tên và định dạng file để CDN trả đúng loại ảnh."""
    jobs = {320: {r["filepath"] for rows in splits.values() for r in rows} | {r["filepath"] for r in data["not_photo"]}}
    test = {r["filepath"] for r in splits["test"]}
    jobs[160], jobs[640] = test, test
    for size, files in jobs.items():
        for rel in sorted(files):
            img = open_rgb(RAW_DIR / rel)
            img.thumbnail((size, size), Image.LANCZOS)
            dst = public / "thumbs" / str(size) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            fmt = FORMATS.get(dst.suffix.lower(), "JPEG")
            img.save(dst, format=fmt, **({"quality": 85} if fmt in ("JPEG", "WEBP") else {}))
    return sum(len(f) for f in jobs.values())


def folder_mb(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def build(model_base_url, out=OUT):
    # Xoá bản cũ nhưng giữ .vercel/ (liên kết tới project trên Vercel, do `vercel deploy` tạo)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        if old.name != ".vercel":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    for p in TEMPLATE.iterdir():
        if p.is_file():
            shutil.copy2(p, out / p.name)
    for rel in ("src/__init__.py", "src/data/__init__.py", "src/data/dataset.py"):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, out / rel)

    models = []
    (out / "models").mkdir(exist_ok=True)
    for name, bundled in MODELS:
        onnx_path = check_onnx(name)
        entry = {"file": f"{name}.onnx", "threshold": threshold(name)}
        if bundled:
            shutil.copy2(onnx_path, out / "models" / onnx_path.name)
            entry["path"] = f"models/{onnx_path.name}"
        else:
            entry["url"] = f"{model_base_url.rstrip('/')}/{onnx_path.name}"
        models.append(entry)

    site = out / "site_data"
    site.mkdir()
    (site / "config.json").write_text(json.dumps({"models": models}, indent=2), encoding="utf-8")
    print("Tính sẵn số liệu cho các trang...")
    splits, data = site_data(site)

    public = out / "public"
    shutil.copytree(ROOT / "web", public)
    print("Tạo ảnh thu nhỏ...")
    n = thumbnails(public, splits, data)

    total = folder_mb(out) - (folder_mb(out / '.vercel') if (out / '.vercel').exists() else 0)
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"\nĐã tạo {shown}: {total:.0f} MB "
          f"(trang web + {n} ảnh thu nhỏ {folder_mb(public):.0f} MB, model đi kèm {folder_mb(out / 'models'):.0f} MB)")
    print("Model:", ", ".join(f"{m['file']} (ngưỡng {m['threshold']})" for m in models))
    if total > LIMIT_MB:
        raise SystemExit(f"Quá {LIMIT_MB} MB: Vercel gói miễn phí sẽ từ chối.")
    return out


def main():
    p = argparse.ArgumentParser(description="Đóng gói web dashboard cho Vercel")
    p.add_argument("--model-base-url", required=True,
                   help="Thư mục chứa các file .onnx lớn, ví dụ https://huggingface.co/<tên>/<repo>/resolve/main")
    args = p.parse_args()
    build(args.model_base_url)


if __name__ == "__main__":
    main()
