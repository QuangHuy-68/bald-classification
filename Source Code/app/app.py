"""App Streamlit: dự đoán Bald / Not bald + dashboard kết quả model và dữ liệu.

Chạy từ thư mục gốc dự án:
    streamlit run app/app.py

Các trang nằm trong app/app_pages/:
    predict.py  - tải ảnh lên, dự đoán (trang mặc định)
    results.py  - benchmark, kết quả trên tập test, đường train, ảnh đoán sai
    data.py     - dữ liệu sau khi làm sạch: số ảnh bị loại, chia train / val / test
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for p in (ROOT, APP_DIR):  # để import được src.* và dashboard_ui khi chạy bằng streamlit
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st

st.set_page_config(page_icon=":material/face:", layout="wide")

page = st.navigation(
    [
        st.Page(
            APP_DIR / "app_pages" / "predict.py",
            title="Predict",
            icon=":material/photo_camera:",
            default=True,
            help="Upload a photo and get a Bald / Not bald prediction. "
                 "Choose the model and decision threshold in the sidebar.",
        ),
        st.Page(
            APP_DIR / "app_pages" / "results.py",
            title="Model results",
            icon=":material/monitoring:",
            help="Benchmark of every trained model, test-set results of the chosen model, "
                 "training curves and the photos it got wrong.",
        ),
        st.Page(
            APP_DIR / "app_pages" / "data.py",
            title="Dataset",
            icon=":material/photo_library:",
            help="How the Kaggle photos were cleaned (duplicates, label conflicts, "
                 "non-photos) and split into train, validation and test sets.",
        ),
    ],
    position="top",
)
page.run()
