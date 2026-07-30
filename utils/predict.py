"""
Inference helper for the Crop Disease Detection Streamlit page.
Loads the requested trained model (cached) and runs prediction on a
single uploaded image.
"""

import os
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from src import config
from src.treatment_dict import get_treatment_info
from utils.model_downloader import ensure_model_file


@st.cache_resource(show_spinner=False)
def load_model(model_key):
    filename = config.MODEL_REGISTRY[model_key]["filename"]
    ckpt_path = ensure_model_file(filename, config.MODELS_DIR)
    if not os.path.exists(ckpt_path):
        return None
    return tf.keras.models.load_model(ckpt_path)


@st.cache_data(show_spinner=False)
def load_class_names():
    path = os.path.join(config.MODELS_DIR, "class_names.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def preprocess_image(pil_image):
    img = pil_image.convert("RGB").resize(config.IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)


def predict_disease(pil_image, model_key):
    """
    Returns a dict:
        {
          "success": bool,
          "message": str (only if not success),
          "class_name": str,
          "display_name": str,
          "confidence": float (0-100),
          "treatment": list[str],
          "prevention": list[str],
          "top_k": [(class_name, confidence), ...]
        }
    """
    model = load_model(model_key)
    class_names = load_class_names()

    if model is None or class_names is None:
        return {
            "success": False,
            "message": (
                f"No trained checkpoint found for {model_key}. "
                f"Run: python -m src.train_disease_model --model {model_key}"
            ),
        }

    x = preprocess_image(pil_image)
    preds = model.predict(x, verbose=0)[0]

    top_indices = np.argsort(preds)[::-1][:3]
    top_k = [(class_names[i], float(preds[i]) * 100) for i in top_indices]

    best_idx = int(top_indices[0])
    class_name = class_names[best_idx]
    confidence = float(preds[best_idx]) * 100

    info = get_treatment_info(class_name)

    return {
        "success": True,
        "class_name": class_name,
        "display_name": info["display_name"],
        "confidence": confidence,
        "treatment": info["treatment"],
        "prevention": info["prevention"],
        "top_k": top_k,
    }
