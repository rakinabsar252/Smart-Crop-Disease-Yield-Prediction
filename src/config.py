"""
Central configuration for the Crop Disease Detection module.
Edit DATASET_DIR to point at your local copy of the PlantVillage
(or any ImageFolder-style) dataset:

datasets/
└── disease_dataset/
    ├── Tomato___Early_blight/
    ├── Tomato___Late_blight/
    ├── Tomato___healthy/
    ├── Potato___Early_blight/
    ├── ...
    └── <class_name>/
          img1.jpg
          img2.jpg
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "datasets", "disease_dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

for d in (MODELS_DIR, REPORTS_DIR, LOGS_DIR):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Image / training parameters
# ---------------------------------------------------------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15   # carved out of the training folder before training starts
EPOCHS_HEAD = 8      # epochs training only the new classification head
EPOCHS_FINE_TUNE = 12  # epochs fine-tuning the top layers of the backbone
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5

# ---------------------------------------------------------------------------
# Model registry -> used by train_disease_model.py, evaluate.py and the
# Streamlit app so all three stay in sync.
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "CNN": {
        "filename": "cnn_model.keras",
        "type": "scratch",
    },
    "MobileNetV2": {
        "filename": "mobilenetv2.keras",
        "type": "transfer",
        "backbone": "MobileNetV2",
    },
    "EfficientNetB0": {
        "filename": "efficientnet.keras",
        "type": "transfer",
        "backbone": "EfficientNetB0",
    },
    "ResNet50": {
        "filename": "resnet50.keras",
        "type": "transfer",
        "backbone": "ResNet50",
    },
}

# ---------------------------------------------------------------------------
# Module 2 — Crop Yield Prediction
# ---------------------------------------------------------------------------
# Point this at your Kaggle CSV (e.g. "Crop_Yield_Prediction_Dataset.csv" or
# similar). Place the file in datasets/ and update the filename below.
YIELD_CSV_PATH = os.path.join(BASE_DIR, "datasets", "crop_yield.csv")

# The column in your CSV that holds the value to predict. Common Kaggle
# names: "Yield", "Yield_kg_per_hectare", "Production". Change to match
# your file — the loader also tries a few common aliases automatically.
YIELD_TARGET_COLUMN = "yeild"

# Columns treated as categorical (one-hot encoded) if present in the CSV.
# Any of these not found in the actual file are simply skipped.
YIELD_CATEGORICAL_COLUMNS = ["Crop", "State", "Season", "Soil_Type", "Soil Type"]

# Columns treated as numeric (scaled) if present in the CSV. Any of these
# not found in the actual file are simply skipped.
YIELD_NUMERIC_COLUMNS = [
    "Rainfall", "Rainfall_mm", "Temperature", "temp", "Humidity", "Area",
    "Nitrogen", "N", "Phosphorus", "P", "Potassium", "K",
    "Fertilizer", "Fertilizer_Used", "Pesticide",
]

YIELD_MODELS_DIR = os.path.join(MODELS_DIR)
YIELD_TEST_SIZE = 0.2
YIELD_SEED = 42

YIELD_MODEL_REGISTRY = {
    "XGBoost": {"filename": "xgboost.pkl"},
    "CatBoost": {"filename": "catboost.pkl"},
    "LightGBM": {"filename": "lightgbm.pkl"},
    "Random Forest": {"filename": "randomforest.pkl"},
}

# ---------------------------------------------------------------------------
# Module 3 — Fertilizer Recommendation
# ---------------------------------------------------------------------------
# Point this at your Kaggle CSV (e.g. "Fertilizer_Prediction.csv").
FERTILIZER_CSV_PATH = os.path.join(BASE_DIR, "datasets", "fertilizer.csv")

# The column holding the fertilizer name to predict. Common Kaggle names:
# "Fertilizer Name", "Fertilizer", "Fertilizer_Name".
FERTILIZER_TARGET_COLUMN = "Fertilizer Name"

FERTILIZER_CATEGORICAL_COLUMNS = ["Crop Type", "Crop_Type", "Soil Type", "Soil_Type"]

FERTILIZER_NUMERIC_COLUMNS = [
    "Temperature", "Temparature", "Humidity", "Humidity ", "Moisture",
    "Nitrogen", "N", "Phosphorous", "Phosphorus", "P", "Potassium", "K", "pH",
]

FERTILIZER_MODELS_DIR = os.path.join(MODELS_DIR)
FERTILIZER_TEST_SIZE = 0.2
FERTILIZER_SEED = 42

FERTILIZER_MODEL_REGISTRY = {
    "Random Forest": {"filename": "fert_randomforest.pkl"},
    "XGBoost": {"filename": "fert_xgboost.pkl"},
    "SVM": {"filename": "fert_svm.pkl"},
    "KNN": {"filename": "fert_knn.pkl"},
}

# ---------------------------------------------------------------------------
# Module 4 — Weather-Based Farming Recommendation
# ---------------------------------------------------------------------------
# Point this at your weather CSV. Kaggle rarely has a ready-made "farming
# action" label, so this is usually either:
#   (a) a weather CSV you've labeled yourself with an action column
#       (Irrigate / Avoid Spraying / Harvest / No Action), or
#   (b) any weather CSV — in which case set WEATHER_USE_RULE_LABELS = True
#       below and the pipeline will auto-generate rule-based labels from
#       rainfall/humidity so you can still train and demo the module.
WEATHER_CSV_PATH = os.path.join(BASE_DIR, "datasets", "weather.csv")

# If your CSV already has a farming-action column, put its name here.
WEATHER_TARGET_COLUMN = "Recommendation"

# Set True if your CSV has NO action/label column yet, and you want the
# pipeline to derive one automatically from rainfall/humidity rules.
WEATHER_USE_RULE_LABELS = True

WEATHER_CATEGORICAL_COLUMNS = ["Season"]

WEATHER_NUMERIC_COLUMNS = [
    "Temperature", "Humidity", "Rainfall", "Wind Speed", "Wind_Speed", "Pressure",
]

WEATHER_MODELS_DIR = os.path.join(MODELS_DIR)
WEATHER_TEST_SIZE = 0.2
WEATHER_SEED = 42

WEATHER_MODEL_REGISTRY = {
    "LightGBM": {"filename": "weather_lightgbm.pkl"},
    "Random Forest": {"filename": "weather_randomforest.pkl"},
    "XGBoost": {"filename": "weather_xgboost.pkl"},
}