"""
Inference helper for the Crop Yield Prediction Streamlit page.
Loads the requested trained model + shared preprocessor (cached) and runs
prediction on a single form submission.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.yield_preprocessing import PREPROCESSOR_PATH, FEATURE_META_PATH


@st.cache_resource(show_spinner=False)
def load_yield_model(model_key):
    ckpt_path = os.path.join(config.YIELD_MODELS_DIR, config.YIELD_MODEL_REGISTRY[model_key]["filename"])
    if not os.path.exists(ckpt_path):
        return None
    return joblib.load(ckpt_path)


@st.cache_resource(show_spinner=False)
def load_yield_preprocessor():
    if not os.path.exists(PREPROCESSOR_PATH) or not os.path.exists(FEATURE_META_PATH):
        return None, None
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    with open(FEATURE_META_PATH, "r") as f:
        meta = json.load(f)
    return preprocessor, meta


@st.cache_data(show_spinner=False)
def load_yield_metrics():
    path = os.path.join(config.REPORTS_DIR, "yield_model_metrics.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def predict_yield(model_key, form_values: dict):
    """
    form_values: dict mapping column name -> user-entered value. Only keys
    matching the columns the preprocessor was actually fit on are used;
    any missing ones are left as NaN and imputed the same way training was.

    Returns dict:
        {"success": bool, "message": str (if failed),
         "prediction": float, "r2": float or None}
    """
    model = load_yield_model(model_key)
    preprocessor, meta = load_yield_preprocessor()

    if model is None or preprocessor is None:
        return {
            "success": False,
            "message": (
                f"No trained checkpoint / preprocessor found for {model_key}. "
                f"Run: python -m src.train_yield_model --model {model_key}"
            ),
        }

    all_cols = meta["categorical_columns"] + meta["numeric_columns"]
    row = {col: form_values.get(col, np.nan) for col in all_cols}
    X = pd.DataFrame([row])

    X_enc = preprocessor.transform(X)
    pred = float(model.predict(X_enc)[0])

    metrics = load_yield_metrics()
    r2 = metrics.get(model_key, {}).get("r2")

    return {"success": True, "prediction": pred, "r2": r2}
