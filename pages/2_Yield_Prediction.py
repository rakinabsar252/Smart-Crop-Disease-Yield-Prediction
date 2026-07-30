"""
Module 2 — Crop Yield Prediction
Fill in crop/soil/environmental details, choose a model, and get a
predicted yield with the model's R² score shown as a confidence indicator.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from utils.sidebar_theme import apply_sidebar_theme

from src import config
from src.yield_preprocessing import FEATURE_META_PATH
from utils.predict_yield import predict_yield, load_yield_preprocessor
from utils.report_generator import generate_prediction_pdf, generate_prediction_csv

st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌾", layout="wide")

apply_sidebar_theme()

st.markdown("## 🌾 Crop Yield Prediction")
st.write("Enter crop, soil and environmental details, select a model, and predict expected yield.")
st.write("---")

preprocessor, meta = load_yield_preprocessor()

if meta is None:
    st.warning(
        "No trained yield model / preprocessor found yet.\n\n"
        "1. Place your Kaggle CSV at `datasets/crop_yield.csv` "
        "(or update `YIELD_CSV_PATH` in `src/config.py`).\n"
        "2. Run `python -m src.train_yield_model` to train all 4 models.\n"
        "3. Reload this page."
    )
    st.stop()

cat_cols = meta["categorical_columns"]
num_cols = meta["numeric_columns"]

# Pull the actual category options seen during training, straight from the
# fitted OneHotEncoder, so the dropdowns always match your real dataset.
cat_options = {}
try:
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    for col, categories in zip(cat_cols, ohe.categories_):
        cat_options[col] = [str(c) for c in categories]
except Exception:
    cat_options = {c: [] for c in cat_cols}

left, right = st.columns([1, 1])
form_values = {}

with left:
    st.markdown("#### 📋 Crop & Field Details")
    for col in cat_cols:
        options = cat_options.get(col) or ["(no options found)"]
        form_values[col] = st.selectbox(col.replace("_", " "), options=options)

    st.markdown("#### 🌡️ Environmental & Soil Values")
    for col in num_cols:
        form_values[col] = st.number_input(col.replace("_", " "), value=0.0, step=1.0)

    st.write("---")
    st.markdown("#### 🧪 Select Model")
    model_key = st.radio(
        "Model",
        options=list(config.YIELD_MODEL_REGISTRY.keys()),
        horizontal=True,
        label_visibility="collapsed",
    )

    predict_clicked = st.button("🔍 Predict Yield", use_container_width=True)

with right:
    st.markdown("#### 📊 Output")

    if predict_clicked:
        with st.spinner(f"Running {model_key} inference..."):
            result = predict_yield(model_key, form_values)

        if not result["success"]:
            st.error(result["message"])
        else:
            st.success("Prediction complete")
            st.metric("Expected Yield", f"{result['prediction']:.2f}")
            if result["r2"] is not None:
                st.metric("Model Confidence (R² on test set)", f"{result['r2'] * 100:.1f}%")
            else:
                st.caption("Run src/evaluate_yield.py to compute this model's R² score.")

            st.write("---")
            report_fields = {"Expected Yield": f"{result['prediction']:.2f}"}
            if result["r2"] is not None:
                report_fields["Model R² (test set)"] = f"{result['r2'] * 100:.1f}%"
            report_fields.update({k: v for k, v in form_values.items()})

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                pdf_bytes = generate_prediction_pdf("Crop Yield Prediction", model_key, report_fields)
                st.download_button(
                    "📄 Download Report (PDF)", data=pdf_bytes,
                    file_name="yield_prediction_report.pdf",
                    mime="application/pdf", use_container_width=True,
                )
            with dl_col2:
                csv_bytes = generate_prediction_csv("Crop Yield Prediction", model_key, report_fields)
                st.download_button(
                    "⬇️ Download (CSV)", data=csv_bytes,
                    file_name="yield_prediction_report.csv",
                    mime="text/csv", use_container_width=True,
                )
    else:
        st.caption("Fill in the details, choose a model, then click **Predict Yield**.")