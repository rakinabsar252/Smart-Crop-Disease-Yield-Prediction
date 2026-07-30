"""
Module 3 — Fertilizer Recommendation
Fill in crop/soil/nutrient details, choose a model, and get a recommended
fertilizer with confidence and an alternative suggestion.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from utils.sidebar_theme import apply_sidebar_theme

from src import config
from utils.predict_fertilizer import predict_fertilizer, load_fertilizer_preprocessor
from utils.report_generator import generate_prediction_pdf, generate_prediction_csv

st.set_page_config(page_title="Fertilizer Recommendation", page_icon="🧪", layout="wide")

apply_sidebar_theme()

st.markdown("## 🧪 Fertilizer Recommendation")
st.write("Enter crop, soil and nutrient details, select a model, and get a fertilizer recommendation.")
st.write("---")

preprocessor, label_encoder, meta = load_fertilizer_preprocessor()

if meta is None:
    st.warning(
        "No trained fertilizer model / preprocessor found yet.\n\n"
        "1. Place your Kaggle CSV at `datasets/fertilizer.csv` "
        "(or update `FERTILIZER_CSV_PATH` in `src/config.py`).\n"
        "2. Run `python -m src.train_fertilizer_model` to train all 4 models.\n"
        "3. Reload this page."
    )
    st.stop()

cat_cols = meta["categorical_columns"]
num_cols = meta["numeric_columns"]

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
    st.markdown("#### 📋 Crop & Soil Details")
    for col in cat_cols:
        options = cat_options.get(col) or ["(no options found)"]
        form_values[col] = st.selectbox(col.replace("_", " "), options=options)

    st.markdown("#### 🌱 Nutrient & Environmental Values")
    for col in num_cols:
        form_values[col] = st.number_input(col.replace("_", " "), value=0.0, step=1.0)

    st.write("---")
    st.markdown("#### 🧪 Select Model")
    model_key = st.radio(
        "Model",
        options=list(config.FERTILIZER_MODEL_REGISTRY.keys()),
        horizontal=True,
        label_visibility="collapsed",
    )

    predict_clicked = st.button("🔍 Recommend", use_container_width=True)

with right:
    st.markdown("#### 📊 Output")

    if predict_clicked:
        with st.spinner(f"Running {model_key} inference..."):
            result = predict_fertilizer(model_key, form_values)

        if not result["success"]:
            st.error(result["message"])
        else:
            st.success(f"**Recommended Fertilizer:** {result['recommended']}")
            st.metric("Confidence", f"{result['confidence']:.2f}%")

            if result["alternative"]:
                st.markdown(f"**Alternative:** {result['alternative']}")

            if result["accuracy"] is not None:
                st.caption(f"{model_key} test-set accuracy: {result['accuracy'] * 100:.1f}%")
            else:
                st.caption("Run src/evaluate_fertilizer.py to compute this model's accuracy.")

            st.write("---")
            report_fields = {"Recommended Fertilizer": result["recommended"],
                              "Confidence": f"{result['confidence']:.2f}%"}
            if result["alternative"]:
                report_fields["Alternative"] = result["alternative"]
            report_fields.update({k: v for k, v in form_values.items()})

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                pdf_bytes = generate_prediction_pdf("Fertilizer Recommendation", model_key, report_fields)
                st.download_button(
                    "📄 Download Report (PDF)", data=pdf_bytes,
                    file_name="fertilizer_recommendation_report.pdf",
                    mime="application/pdf", use_container_width=True,
                )
            with dl_col2:
                csv_bytes = generate_prediction_csv("Fertilizer Recommendation", model_key, report_fields)
                st.download_button(
                    "⬇️ Download (CSV)", data=csv_bytes,
                    file_name="fertilizer_recommendation_report.csv",
                    mime="text/csv", use_container_width=True,
                )
    else:
        st.caption("Fill in the details, choose a model, then click **Recommend**.")