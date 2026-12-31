"""Trang dự đoán: tải ảnh lên -> Bald / Not bald."""
import streamlit as st
from PIL import UnidentifiedImageError

from dashboard_ui import MODELS_DIR
from src.data.dataset import CLASSES, DISPLAY_NAMES, load_image, open_rgb
from src.models.predictor import list_models, load_predictor
from src.utils.metrics import load_threshold

PREFERRED_MODEL = "best_model"  # best_model.keras hoặc best_model.pt
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp", "gif", "bmp", "heic", "heif"]
UNSURE_MARGIN = 0.15  # xác suất cách ngưỡng < 0.15 -> cảnh báo "không chắc chắn"

st.set_page_config(layout="centered")  # chỉ áp dụng cho trang này


@st.cache_resource(show_spinner="Loading model...")
def get_predictor(path):
    """Model Keras (.keras) hoặc PyTorch (.pt), kiểm tra đúng quy ước input / output."""
    return load_predictor(path)


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
models = list_models(MODELS_DIR, PREFERRED_MODEL)
if not models:
    st.sidebar.error("No model found in `models/`.")
    st.error(
        "No model file found. Put `best_model.keras` (or a `.pt` model) in `models/`, "
        "or train one with `python -m src.train --backbone mobilenet_v2`."
    )
    st.stop()

model_path = st.sidebar.selectbox("Model", models, format_func=lambda p: p.name)
tuned = load_threshold(model_path)
threshold = st.sidebar.slider(
    "Decision threshold for *Bald*", 0.05, 0.95,
    0.50 if tuned is None else tuned, 0.01,
    key=f"threshold_{model_path.name}",  # đổi model -> về ngưỡng của model đó
    help="An image is labelled Bald when P(Bald) ≥ threshold.",
)
st.sidebar.caption(
    f"Default threshold: **{tuned:.2f}** (tuned on the validation set)."
    if tuned is not None else
    "Default threshold: 0.50 (run the evaluation on the validation set to tune it)."
)
st.sidebar.caption(
    "Preprocessing: the photo is padded to a square (not cropped or stretched) "
    "and resized to 224×224."
)

# ---------------- Main ----------------
st.title("Bald classification", icon=":material/face:")
st.write("Upload a photo of a person's head to predict whether they are **bald** or **not bald**.")

uploaded = st.file_uploader("Choose an image", type=UPLOAD_TYPES)
if uploaded is None:
    st.info("Tip: use a clear photo where the top of the head is visible.")
    st.stop()

try:
    preview = open_rgb(uploaded)
    uploaded.seek(0)
    x = load_image(uploaded)
except (UnidentifiedImageError, OSError, ValueError):
    st.error("Cannot read this file. Please upload a valid image.")
    st.stop()

try:
    predictor = get_predictor(str(model_path))
except Exception as err:  # model hỏng hoặc sai quy ước input / output
    st.error(f"Cannot load model `{model_path.name}`: {err}")
    st.stop()

with st.spinner("Predicting..."):
    p_bald = float(predictor.predict_proba(x[None])[0])

probs = {"notbald": 1 - p_bald, "bald": p_bald}
label = "bald" if p_bald >= threshold else "notbald"

col_img, col_res = st.columns([1, 1], gap="large")
with col_img:
    st.image(preview, caption=uploaded.name, width="stretch", alt="The uploaded photo")
with col_res:
    st.subheader("Prediction")
    st.metric("Result", DISPLAY_NAMES[label],
              f"P(Bald) = {p_bald:.2f} · threshold {threshold:.2f}", delta_color="off")
    for cls in CLASSES:
        st.progress(probs[cls], text=f"{DISPLAY_NAMES[cls]}: {probs[cls]:.1%}")
    if abs(p_bald - threshold) < UNSURE_MARGIN:
        st.warning("Uncertain: the probability is close to the decision threshold.")

st.divider()
st.caption(
    "Limitations: the model was trained on about 750 unique web photos. It may be less "
    "reliable for unusual angles, hats or head coverings, low-quality photos, or partial hair "
    "loss. This is a class project, not a medical diagnosis. "
    "See **Model results** for how well each model does on unseen photos."
)
