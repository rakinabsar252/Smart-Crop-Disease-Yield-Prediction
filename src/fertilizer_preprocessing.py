"""
Data loading & preprocessing for Fertilizer Recommendation.

Works with your own Kaggle CSV — auto-detects which of the expected
categorical/numeric columns actually exist in your file. Point
src/config.FERTILIZER_CSV_PATH at your file and confirm
FERTILIZER_TARGET_COLUMN matches your target column name (the fertilizer
name to classify).
"""

import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src import config

TARGET_ALIASES = ["Fertilizer Name", "Fertilizer_Name", "Fertilizer", "fertilizer"]

PREPROCESSOR_PATH = os.path.join(config.FERTILIZER_MODELS_DIR, "fertilizer_preprocessor.pkl")
LABEL_ENCODER_PATH = os.path.join(config.FERTILIZER_MODELS_DIR, "fertilizer_label_encoder.pkl")
FEATURE_META_PATH = os.path.join(config.FERTILIZER_MODELS_DIR, "fertilizer_feature_meta.json")


def _resolve_target_column(df):
    if config.FERTILIZER_TARGET_COLUMN in df.columns:
        return config.FERTILIZER_TARGET_COLUMN
    for alias in TARGET_ALIASES:
        if alias in df.columns:
            return alias
    raise ValueError(
        f"Could not find target column '{config.FERTILIZER_TARGET_COLUMN}' (or common aliases) "
        f"in the CSV. Columns found: {list(df.columns)}. "
        f"Set config.FERTILIZER_TARGET_COLUMN to the correct name."
    )


def load_raw_dataframe():
    if not os.path.exists(config.FERTILIZER_CSV_PATH):
        raise FileNotFoundError(
            f"Fertilizer dataset not found at {config.FERTILIZER_CSV_PATH}. "
            "Place your Kaggle fertilizer-recommendation CSV there (or update "
            "FERTILIZER_CSV_PATH in src/config.py)."
        )
    return pd.read_csv(config.FERTILIZER_CSV_PATH)


def build_feature_lists(df, target_col):
    available_cols = [c for c in df.columns if c != target_col]

    cat_cols = [c for c in config.FERTILIZER_CATEGORICAL_COLUMNS if c in available_cols]
    num_cols = [c for c in config.FERTILIZER_NUMERIC_COLUMNS if c in available_cols]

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
    df = load_raw_dataframe()
    target_col = _resolve_target_column(df)
    df = df.dropna(subset=[target_col])

    cat_cols, num_cols = build_feature_lists(df, target_col)

    X = df[cat_cols + num_cols]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target_col].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.FERTILIZER_TEST_SIZE, random_state=config.FERTILIZER_SEED,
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

    os.makedirs(config.FERTILIZER_MODELS_DIR, exist_ok=True)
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
