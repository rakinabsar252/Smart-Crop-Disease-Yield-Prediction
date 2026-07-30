"""
Inference helper for the Weather-Based Recommendation Streamlit page.
Loads the requested trained model + shared preprocessor/label encoder
(cached) and runs prediction on a single form submission.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.weather_preprocessing import PREPROCESSOR_PATH, LABEL_ENCODER_PATH, FEATURE_META_PATH
from utils.model_downloader import ensure_model_file


@st.cache_resource(show_spinner=False)
def load_weather_model(model_key):
    filename = config.WEATHER_MODEL_REGISTRY[model_key]["filename"]
    ckpt_path = ensure_model_file(filename, config.WEATHER_MODELS_DIR)
    if not os.path.exists(ckpt_path):
        return None
    return joblib.load(ckpt_path)


@st.cache_resource(show_spinner=False)
def load_weather_preprocessor():
    if not (os.path.exists(PREPROCESSOR_PATH) and os.path.exists(LABEL_ENCODER_PATH) and os.path.exists(FEATURE_META_PATH)):
        return None, None, None
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    with open(FEATURE_META_PATH, "r") as f:
        meta = json.load(f)
    return preprocessor, label_encoder, meta


@st.cache_data(show_spinner=False)
def load_weather_metrics():
    path = os.path.join(config.REPORTS_DIR, "weather_model_metrics.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def predict_weather(model_key, form_values: dict):
    """
    Returns dict:
        {"success": bool, "message": str (if failed),
         "recommendation": str, "confidence": float, "accuracy": float or None}
    """
    model = load_weather_model(model_key)
    preprocessor, label_encoder, meta = load_weather_preprocessor()

    if model is None or preprocessor is None:
        return {
            "success": False,
            "message": (
                f"No trained checkpoint / preprocessor found for {model_key}. "
                f"Run: python -m src.train_weather_model --model {model_key}"
            ),
        }

    all_cols = meta["categorical_columns"] + meta["numeric_columns"]
    row = {col: form_values.get(col, np.nan) for col in all_cols}
    X = pd.DataFrame([row])
    X_enc = preprocessor.transform(X)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_enc)[0]
    else:
        pred_idx = int(model.predict(X_enc)[0])
        probs = np.zeros(len(label_encoder.classes_))
        probs[pred_idx] = 1.0

    best_idx = int(np.argmax(probs))
    recommendation = label_encoder.inverse_transform([best_idx])[0]
    confidence = float(probs[best_idx]) * 100

    metrics = load_weather_metrics()
    accuracy = metrics.get(model_key, {}).get("accuracy")

    return {
        "success": True,
        "recommendation": str(recommendation),
        "confidence": confidence,
        "accuracy": accuracy,
    }
