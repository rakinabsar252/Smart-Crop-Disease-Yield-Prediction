"""
Module 1 — Crop Disease Detection
Upload a leaf image, choose a model, and get a disease prediction with
confidence score, recommended treatment and prevention tips.
"""

import sys
import os

# allow "from src...." / "from utils...." imports when Streamlit runs this
# file directly from the pages/ folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from utils.sidebar_theme import apply_sidebar_theme
from PIL import Image

from src import config
from utils.predict import predict_disease
from utils.report_generator import generate_prediction_pdf, generate_prediction_csv

st.set_page_config(page_title="Crop Disease Detection", page_icon="🌿", layout="wide")

apply_sidebar_theme()

st.markdown("## 🌿 Crop Disease Detection")
st.write("Upload a crop leaf image and select a model to detect disease, confidence, and get treatment advice.")
st.write("---")

left, right = st.columns([1, 1])

with left:
    st.markdown("#### 📤 Upload Crop Leaf Image")
    uploaded_file = st.file_uploader("Choose Image", type=["jpg", "jpeg", "png"])

    image = None
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Image Preview", use_column_width=True)

    st.write("---")
    st.markdown("#### 🧪 Select Model")
    model_key = st.radio(
        "Model",
        options=list(config.MODEL_REGISTRY.keys()),
        horizontal=True,
        label_visibility="collapsed",
    )

    predict_clicked = st.button("🔍 Predict", use_container_width=True)

with right:
    st.markdown("#### 📊 Prediction")

    if predict_clicked:
        if image is None:
            st.warning("Please upload an image first.")
        else:
            with st.spinner(f"Running {model_key} inference..."):
                result = predict_disease(image, model_key)

            if not result["success"]:
                st.error(result["message"])
                st.caption(
                    "Tip: place your Kaggle PlantVillage-style dataset in "
                    "`datasets/disease_dataset/<class_name>/*.jpg`, then run "
                    "`python -m src.train_disease_model` before predicting."
                )
            else:
                st.success(f"**Disease:** {result['display_name']}")
                st.metric("Confidence", f"{result['confidence']:.2f}%")

                st.markdown("**✅ Recommended Treatment**")
                for t in result["treatment"]:
                    st.markdown(f"- {t}")

                st.markdown("**🛡️ Prevention Tips**")
                for p in result["prevention"]:
                    st.markdown(f"- {p}")

                with st.expander("Top-3 predictions"):
                    for cls, conf in result["top_k"]:
                        st.write(f"{cls}: {conf:.2f}%")

                st.write("---")
                report_fields = {
                    "Disease": result["display_name"],
                    "Confidence": f"{result['confidence']:.2f}%",
                    "Recommended Treatment": "; ".join(result["treatment"]),
                    "Prevention Tips": "; ".join(result["prevention"]),
                }
                image_bytes = None
                try:
                    buf = io.BytesIO()
                    image.convert("RGB").save(buf, format="PNG")
                    image_bytes = buf.getvalue()
                except Exception:
                    pass

                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    pdf_bytes = generate_prediction_pdf(
                        "Crop Disease Detection", model_key, report_fields, image_bytes
                    )
                    st.download_button(
                        "📄 Download Report (PDF)", data=pdf_bytes,
                        file_name="disease_detection_report.pdf",
                        mime="application/pdf", use_container_width=True,
                    )
                with dl_col2:
                    csv_bytes = generate_prediction_csv("Crop Disease Detection", model_key, report_fields)
                    st.download_button(
                        "⬇️ Download (CSV)", data=csv_bytes,
                        file_name="disease_detection_report.csv",
                        mime="text/csv", use_container_width=True,
                    )
    else:
        st.caption("Upload an image, choose a model, then click **Predict**.")