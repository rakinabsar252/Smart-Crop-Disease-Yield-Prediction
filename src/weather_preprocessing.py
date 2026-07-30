"""
Data loading & preprocessing for Weather-Based Farming Recommendation.

Two supported workflows, controlled by src/config.WEATHER_USE_RULE_LABELS:

1. WEATHER_USE_RULE_LABELS = False (default)
   Your CSV already has an action/label column (e.g. "Irrigate Today",
   "Avoid Spraying", "Harvest Tomorrow", "No Action"). Set
   WEATHER_TARGET_COLUMN to that column's name.

2. WEATHER_USE_RULE_LABELS = True
   Your CSV is plain weather data (temperature, humidity, rainfall, wind,
   pressure) with no action column. The pipeline derives simple rule-based
   labels automatically so the module can still be trained and demoed:
       - Rainfall > 70%  -> "Avoid Irrigation"
       - Humidity > 80%  -> "High Disease Risk - Avoid Spraying"
       - Rainfall < 20 & Humidity < 40 -> "Irrigate Today"
       - otherwise       -> "Normal Conditions - No Action"
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src import config

TARGET_ALIASES = ["Recommendation", "Action", "Farming_Action", "Label"]

PREPROCESSOR_PATH = os.path.join(config.WEATHER_MODELS_DIR, "weather_preprocessor.pkl")
LABEL_ENCODER_PATH = os.path.join(config.WEATHER_MODELS_DIR, "weather_label_encoder.pkl")
FEATURE_META_PATH = os.path.join(config.WEATHER_MODELS_DIR, "weather_feature_meta.json")


def _resolve_target_column(df):
    if config.WEATHER_TARGET_COLUMN in df.columns:
        return config.WEATHER_TARGET_COLUMN
    for alias in TARGET_ALIASES:
        if alias in df.columns:
            return alias
    return None


def _rule_based_label(row, rainfall_col, precip_col, humidity_col):
    humidity = row.get(humidity_col, np.nan)

    is_raining = False
    if rainfall_col is not None:
        rainfall = row.get(rainfall_col, np.nan)
        is_raining = pd.notna(rainfall) and rainfall > 70
    elif precip_col is not None:
        precip_val = str(row.get(precip_col, "")).strip().lower()
        is_raining = precip_val == "rain"

    if is_raining:
        return "Avoid Irrigation"
    if pd.notna(humidity) and humidity > 80:
        return "High Disease Risk - Avoid Spraying"
    if pd.notna(humidity) and humidity < 40 and not is_raining:
        return "Irrigate Today"
    return "Normal Conditions - No Action"


def load_raw_dataframe():
    if not os.path.exists(config.WEATHER_CSV_PATH):
        raise FileNotFoundError(
            f"Weather dataset not found at {config.WEATHER_CSV_PATH}. "
            "Place your Kaggle weather CSV there (or update WEATHER_CSV_PATH in src/config.py)."
        )
    df = pd.read_csv(config.WEATHER_CSV_PATH)

    target_col = _resolve_target_column(df)

    if target_col is None:
        if not config.WEATHER_USE_RULE_LABELS:
            raise ValueError(
                f"Could not find a target column '{config.WEATHER_TARGET_COLUMN}' (or common "
                f"aliases) in the CSV. Columns found: {list(df.columns)}. Either add a labeled "
                f"action column and set WEATHER_TARGET_COLUMN, or set "
                f"WEATHER_USE_RULE_LABELS = True in src/config.py to auto-generate labels."
            )
        rainfall_col = next((c for c in df.columns if c.lower() == "rainfall"), None)
        precip_col = next(
            (c for c in df.columns if c.lower() in ("precip type", "precip_type", "preciptype")),
            None,
        )
        humidity_col = next((c for c in df.columns if c.lower() == "humidity"), None)

        if humidity_col is None or (rainfall_col is None and precip_col is None):
            raise ValueError(
                "WEATHER_USE_RULE_LABELS is True but the CSV must have a 'Humidity' column "
                "plus either a 'Rainfall' or 'Precip Type' column to derive rule-based labels. "
                f"Columns found: {list(df.columns)}."
            )

        # Some Kaggle weather CSVs store humidity as a 0-1 fraction instead of
        # a 0-100 percentage; normalize so the >80 / <40 thresholds still work.
        if df[humidity_col].max() <= 1.5:
            df[humidity_col] = df[humidity_col] * 100

        df["Recommendation"] = df.apply(
            lambda r: _rule_based_label(r, rainfall_col, precip_col, humidity_col), axis=1
        )
        target_col = "Recommendation"

    return df, target_col


def build_feature_lists(df, target_col):
    available_cols = [c for c in df.columns if c != target_col]

    cat_cols = [c for c in config.WEATHER_CATEGORICAL_COLUMNS if c in available_cols]
    num_cols = [c for c in config.WEATHER_NUMERIC_COLUMNS if c in available_cols]

    already_used = set(cat_cols + num_cols)
    for c in available_cols:
        if c in already_used:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    return cat_cols, num_cols


def get_train_test_split():
    df, target_col = load_raw_dataframe()
    df = df.dropna(subset=[target_col])

    cat_cols, num_cols = build_feature_lists(df, target_col)

    X = df[cat_cols + num_cols]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target_col].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.WEATHER_TEST_SIZE, random_state=config.WEATHER_SEED,
        stratify=y if len(set(y)) > 1 else None,
    )

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols))

    if not transformers:
        raise ValueError("No usable feature columns found in the CSV besides the target column.")

    preprocessor = ColumnTransformer(transformers=transformers)
    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)

    os.makedirs(config.WEATHER_MODELS_DIR, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    with open(FEATURE_META_PATH, "w") as f:
        json.dump({
            "categorical_columns": cat_cols,
            "numeric_columns": num_cols,
            "target_column": target_col,
            "classes": label_encoder.classes_.tolist(),
        }, f, indent=2)

    return X_train_enc, X_test_enc, y_train, y_test, cat_cols, num_cols, label_encoder


def load_preprocessor():
    if not os.path.exists(PREPROCESSOR_PATH) or not os.path.exists(LABEL_ENCODER_PATH):
        return None, None, None
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    with open(FEATURE_META_PATH, "r") as f:
        meta = json.load(f)
    return preprocessor, label_encoder, meta