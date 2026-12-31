"""Lọc ảnh lạc đề và ảnh minh hoạ bằng CLIP (lấy từ notebook train của Huế).

CLIP so mỗi ảnh với 3 nhóm câu mô tả:
  - ảnh chụp thật đầu / tóc / da đầu
  - ảnh lạc đề (xe, phong cảnh, động vật...)
  - ảnh minh hoạ (hình vẽ, hoạt hình, infographic, ảnh ghép)
và trả về xác suất thuộc từng nhóm. Ảnh có xác suất lạc đề hoặc minh hoạ
>= REMOVE_CONFIDENCE (0.90) bị loại trước bước lọc trùng.

CLIP cần PyTorch + transformers (nặng), nên điểm chỉ tính MỘT lần và lưu vào
data/raw/clip_scores.csv (giống metadata.csv). src/data/split.py chỉ đọc file CSV
đó, nên chia dữ liệu, train Keras và app không cần cài PyTorch.

Chạy lại (chỉ cần khi data/raw thay đổi), từ thư mục gốc dự án:
    pip install -r requirements-torch.txt
    python -m src.data.screen
"""
import argparse
from pathlib import Path

import pandas as pd

from src.data.dataset import RAW_DIR, open_rgb

CLIP_NAME = "openai/clip-vit-base-patch32"
REMOVE_CONFIDENCE = 0.90
SCORE_COLS = ["hair_photo_probability", "unrelated_probability", "illustration_probability"]
SCORES_FILE = "clip_scores.csv"

HAIR_PHOTO_PROMPTS = [
    "a real photograph of a person's head showing hair and scalp",
    "a real close-up photograph of hair on a person's head",
    "a photograph of a real person with baldness or hair loss",
    "a real photograph of a person's hairstyle or haircut",
    "a real close-up photograph of a scalp with thinning hair",
    "a photograph of an actual person with a shaved or bald head",
]
UNRELATED_PROMPTS = [
    "a photograph of a car or vehicle",
    "a photograph of a landscape, building, or scenery",
    "a photograph of an animal",
    "a photograph of an object unrelated to hair or people",
    "a photograph that does not show a person's head, hair, or scalp",
]
ILLUSTRATION_PROMPTS = [
    "an illustration of a person's head and hair",
    "a cartoon drawing of a human face",
    "a digital graphic showing illustrated faces and hairstyles",
    "a diagram or infographic about hair",
    "a drawing of a bald person",
    "a collage or chart of illustrated people",
]


def flag_not_photo(scores, threshold=REMOVE_CONFIDENCE):
    """True với ảnh lạc đề hoặc ảnh minh hoạ (xác suất >= threshold)."""
    return ((scores["unrelated_probability"] >= threshold)
            | (scores["illustration_probability"] >= threshold))


def load_scores(raw_dir=RAW_DIR):
    """Đọc data/raw/clip_scores.csv. Trả về None nếu chưa có file."""
    path = Path(raw_dir) / SCORES_FILE
    return pd.read_csv(path) if path.exists() else None


def _as_tensor(output):
    """transformers mới trả về object thay vì tensor: lấy tensor đặc trưng ra."""
    import torch

    if torch.is_tensor(output):
        return output
    for name in ("pooler_output", "text_embeds", "image_embeds"):
        value = getattr(output, name, None)
        if value is not None:
            return value
    raise TypeError(f"Không tìm thấy tensor đặc trưng trong {type(output)}")


def score_images(paths, batch_size=16, device=None):
    """Xác suất thuộc 3 nhóm (ảnh tóc thật / lạc đề / minh hoạ) cho từng ảnh."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(CLIP_NAME)
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()

    groups = [HAIR_PHOTO_PROMPTS, UNRELATED_PROMPTS, ILLUSTRATION_PROMPTS]
    results = []
    with torch.no_grad():
        text = processor(text=[p for g in groups for p in g], return_tensors="pt",
                         padding=True).to(device)
        text_feats = _as_tensor(model.get_text_features(**text))
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        group_feats, start = [], 0
        for g in groups:
            group_feats.append(text_feats[start:start + len(g)])
            start += len(g)

        for start in range(0, len(paths), batch_size):
            images = [open_rgb(p) for p in paths[start:start + batch_size]]
            inputs = processor(images=images, return_tensors="pt").to(device)
            feats = _as_tensor(model.get_image_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            # Điểm của mỗi nhóm = câu mô tả giống ảnh nhất trong nhóm
            scores = torch.stack([(feats @ g.T).max(dim=1).values for g in group_feats],
                                 dim=1) * 100
            results.extend(scores.softmax(dim=1).cpu().tolist())
            print(f"Đã kiểm tra {min(start + batch_size, len(paths))}/{len(paths)} ảnh",
                  end="\r")
    print()
    return pd.DataFrame(results, columns=SCORE_COLS)


def main():
    p = argparse.ArgumentParser(description="Chấm điểm ảnh bằng CLIP -> clip_scores.csv")
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    args = p.parse_args()

    raw_dir = Path(args.raw_dir)
    meta = pd.read_csv(raw_dir / "metadata.csv")
    scores = score_images([raw_dir / f for f in meta["filepath"]])
    scores.insert(0, "filepath", meta["filepath"])
    scores.round(4).to_csv(raw_dir / SCORES_FILE, index=False)

    flagged = scores[flag_not_photo(scores)]
    print(f"Ảnh bị đánh dấu lạc đề / minh hoạ: {len(flagged)} / {len(scores)}")
    print(flagged.round(2).to_string(index=False))
    print(f"\nĐã lưu {raw_dir / SCORES_FILE}")


if __name__ == "__main__":
    main()
