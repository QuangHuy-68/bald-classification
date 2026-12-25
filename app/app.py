"""Demo Streamlit: tải ảnh lên -> dự đoán Bald / Not bald.

Chạy từ thư mục gốc dự án:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # để import được src.* khi chạy bằng streamlit

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.data.dataset import (
    CLASSES, DISPLAY_NAMES, check_model_contract, load_image, predict_proba,
)

MODELS_DIR = ROOT / "models"
PREFERRED_MODEL = "best_model.keras"
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp", "gif", "bmp"]
LOW_CONFIDENCE = 0.65

st.set_page_config(page_title="Bald Classification", page_icon="🧑‍🦲", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def get_model(path):
    import tensorflow as tf  # import muộn để giao diện hiện ra nhanh hơn

    model = tf.keras.models.load_model(path)
    check_model_contract(model)
    return model


def list_models():
    """Các file .keras trong models/, ưu tiên best_model.keras lên đầu."""
    models = sorted(MODELS_DIR.glob("*.keras"))
    return sorted(models, key=lambda p: p.name != PREFERRED_MODEL)


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
models = list_models()
if not models:
    st.sidebar.error("No model found in `models/`.")
    st.error(
        "No model file found. Put `best_model.keras` in `models/`, "
        "or create a temporary one with `python -m scripts.train_placeholder`."
    )
    st.stop()

model_path = st.sidebar.selectbox("Model", models, format_func=lambda p: p.name)
threshold = st.sidebar.slider(
    "Decision threshold for *Not bald*", 0.05, 0.95, 0.50, 0.05,
    help="An image is labelled Not bald when P(Not bald) ≥ threshold.",
)
st.sidebar.caption(
    "Input: RGB image resized to 224×224. "
    "Output: probability of each class."
)

# ---------------- Main ----------------
st.title("🧑‍🦲 Bald Classification")
st.write("Upload a photo of a person's head to predict whether they are **bald** or **not bald**.")

if "placeholder" in model_path.name:
    st.warning("You are using a **placeholder** model for testing only. Results are not final.")

uploaded = st.file_uploader("Choose an image", type=UPLOAD_TYPES)
if uploaded is None:
    st.info("Tip: use a clear photo where the top of the head is visible.")
    st.stop()

try:
    with Image.open(uploaded) as im:
        preview = ImageOps.exif_transpose(im).convert("RGB")
    uploaded.seek(0)
    x = load_image(uploaded)
except (UnidentifiedImageError, OSError):
    st.error("Cannot read this file. Please upload a valid image.")
    st.stop()

try:
    model = get_model(str(model_path))
except Exception as err:  # model hỏng hoặc sai quy ước input / output
    st.error(f"Cannot load model `{model_path.name}`: {err}")
    st.stop()

with st.spinner("Predicting..."):
    p_notbald = float(predict_proba(model, x[None])[0])

probs = {"bald": 1 - p_notbald, "notbald": p_notbald}
label = "notbald" if p_notbald >= threshold else "bald"
confidence = probs[label]

col_img, col_res = st.columns([1, 1], gap="large")
with col_img:
    st.image(preview, caption=uploaded.name, width="stretch")
with col_res:
    st.subheader("Prediction")
    st.metric("Result", DISPLAY_NAMES[label], f"{confidence:.1%} confidence", delta_color="off")
    for cls in CLASSES:
        st.progress(probs[cls], text=f"{DISPLAY_NAMES[cls]}: {probs[cls]:.1%}")
    if confidence < LOW_CONFIDENCE:
        st.warning("Low confidence: the model is not sure about this image.")

st.divider()
st.caption(
    "Limitations: the model was trained on ~1,100 web images. It may be less reliable for "
    "unusual angles, hats or head coverings, very low-quality photos, or partial hair loss."
)