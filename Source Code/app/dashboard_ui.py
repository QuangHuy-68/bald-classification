"""Phần dùng chung cho các trang của app: đường dẫn, đọc dữ liệu có cache, lưới ảnh."""
from pathlib import Path

import streamlit as st
from PIL import Image

from src.data.dataset import open_rgb
from src.utils import reports

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
SPLITS_DIR = ROOT / "data" / "splits"
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
THUMB_SIZE = 256


@st.cache_data(show_spinner=False)
def benchmark():
    return reports.load_benchmark(OUT_DIR)


@st.cache_data(show_spinner=False)
def comparison():
    return reports.load_comparison(OUT_DIR)


@st.cache_data(show_spinner=False)
def trained_models():
    return reports.trained_models(OUT_DIR)


@st.cache_data(show_spinner=False)
def history(model):
    return reports.load_history(model, OUT_DIR)


@st.cache_data(show_spinner=False)
def train_summary(model):
    return reports.load_train_summary(model, OUT_DIR)


@st.cache_data(show_spinner=False)
def metrics(stem="best_model", split="test"):
    return reports.load_metrics(stem, split, OUT_DIR)


@st.cache_data(show_spinner=False)
def predictions(stem="best_model", split="test"):
    return reports.load_predictions(stem, split, OUT_DIR)


@st.cache_data(show_spinner=False)
def data_summary():
    return reports.data_summary(SPLITS_DIR)


@st.cache_data(show_spinner=False)
def clip_scores():
    return reports.read_csv(RAW_DIR / "clip_scores.csv")


@st.cache_data(show_spinner=False, max_entries=200)
def thumbnail(filepath):
    """Ảnh thu nhỏ từ data/raw, None nếu chưa tải dataset về."""
    path = RAW_DIR / filepath
    if not path.exists():
        return None
    img = open_rgb(path)
    img.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
    return img


def image_grid(items, columns=6):
    """Lưới ảnh từ data/raw. items: list (filepath, caption, alt).

    Trả về False nếu không có ảnh nào trên máy (chưa tải dataset).
    """
    loaded = [(thumbnail(fp), cap, alt) for fp, cap, alt in items]
    loaded = [x for x in loaded if x[0] is not None]
    if not loaded:
        st.info(
            "Images not found in `data/raw/`. Download the dataset first "
            "(see *Cài đặt* in the README) to see the photos.",
            icon=":material/image_not_supported:",
        )
        return False
    with st.grid(columns, min_column_width=120, gap="small"):
        for img, cap, alt in loaded:
            st.image(img, caption=cap, width="stretch", alt=alt)
    return True


def missing_reports(what, command):
    """Thông báo khi chưa có file kết quả, kèm lệnh để tạo."""
    st.info(f"No {what} yet. Create it with:", icon=":material/hourglass_empty:")
    st.code(command, language="bash")
