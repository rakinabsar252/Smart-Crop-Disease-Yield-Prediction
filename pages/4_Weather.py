"""
Module 4 — Weather-Based Farming Recommendation
Fill in current weather conditions, choose a model, and get a farming
action recommendation (irrigation, spraying, harvest advice, etc.).
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from utils.sidebar_theme import apply_sidebar_theme

from src import config
from utils.predict_weather import predict_weather, load_weather_preprocessor
from utils.report_generator import generate_prediction_pdf, generate_prediction_csv

st.set_page_config(page_title="Weather Recommendation", page_icon="☁️", layout="wide")

apply_sidebar_theme()

st.markdown("## ☁️ Weather-Based Farming Recommendation")
st.write("Enter current weather conditions, select a model, and get a farming action recommendation.")
st.write("---")

preprocessor, label_encoder, meta = load_weather_preprocessor()

if meta is None:
    st.warning(
        "No trained weather model / preprocessor found yet.\n\n"
        "1. Place your weather CSV at `datasets/weather.csv` "
        "(or update `WEATHER_CSV_PATH` in `src/config.py`).\n"
        "2. If your CSV already has a farming-action column, set "
        "`WEATHER_TARGET_COLUMN` to its name. If not, set "
        "`WEATHER_USE_RULE_LABELS = True` to auto-generate labels from "
        "rainfall/humidity.\n"
        "3. Run `python -m src.train_weather_model` to train all 3 models.\n"
        "4. Reload this page."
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
    st.markdown("#### 🌦️ Current Weather Conditions")
    for col in num_cols:
        form_values[col] = st.number_input(col.replace("_", " "), value=0.0, step=1.0)

    for col in cat_cols:
        options = cat_options.get(col) or ["(no options found)"]
        form_values[col] = st.selectbox(col.replace("_", " "), options=options)

    st.write("---")
    st.markdown("#### 🧪 Select Model")
    model_key = st.radio(
        "Model",
        options=list(config.WEATHER_MODEL_REGISTRY.keys()),
        horizontal=True,
        label_visibility="collapsed",
    )

    predict_clicked = st.button("🔍 Predict", use_container_width=True)

with right:
    st.markdown("#### 📊 Output")

    if predict_clicked:
        with st.spinner(f"Running {model_key} inference..."):
            result = predict_weather(model_key, form_values)

        if not result["success"]:
            st.error(result["message"])
        else:
            st.success(f"**Recommendation:** {result['recommendation']}")
            st.metric("Confidence", f"{result['confidence']:.2f}%")

            if result["accuracy"] is not None:
                st.caption(f"{model_key} test-set accuracy: {result['accuracy'] * 100:.1f}%")
            else:
                st.caption("Run src/evaluate_weather.py to compute this model's accuracy.")

            st.write("---")
            report_fields = {"Recommendation": result["recommendation"],
                              "Confidence": f"{result['confidence']:.2f}%"}
            report_fields.update({k: v for k, v in form_values.items()})

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                pdf_bytes = generate_prediction_pdf("Weather Recommendation", model_key, report_fields)
                st.download_button(
                    "📄 Download Report (PDF)", data=pdf_bytes,
                    file_name="weather_recommendation_report.pdf",
                    mime="application/pdf", use_container_width=True,
                )
            with dl_col2:
                csv_bytes = generate_prediction_csv("Weather Recommendation", model_key, report_fields)
                st.download_button(
                    "⬇️ Download (CSV)", data=csv_bytes,
                    file_name="weather_recommendation_report.csv",
                    mime="text/csv", use_container_width=True,
                )
    else:
        st.caption("Enter conditions, choose a model, then click **Predict**.")