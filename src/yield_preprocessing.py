"""
Data loading & preprocessing for Crop Yield Prediction.

Works with your own Kaggle CSV — it auto-detects which of the expected
categorical/numeric columns actually exist in your file, so you don't need
to edit this file just because your column names differ slightly. You only
need to point src/config.YIELD_CSV_PATH at your file and confirm
YIELD_TARGET_COLUMN matches your target column name.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src import config

TARGET_ALIASES = ["Yield", "yield", "Production", "production",
                   "Yield_kg_per_hectare", "Yield_tons_per_hectare"]

PREPROCESSOR_PATH = os.path.join(config.YIELD_MODELS_DIR, "yield_preprocessor.pkl")
FEATURE_META_PATH = os.path.join(config.YIELD_MODELS_DIR, "yield_feature_meta.json")


def _resolve_target_column(df):
    if config.YIELD_TARGET_COLUMN in df.columns:
        return config.YIELD_TARGET_COLUMN
    for alias in TARGET_ALIASES:
        if alias in df.columns:
            return alias
    raise ValueError(
        f"Could not find target column '{config.YIELD_TARGET_COLUMN}' (or common aliases) "
        f"in the CSV. Columns found: {list(df.columns)}. "
        f"Set config.YIELD_TARGET_COLUMN to the correct name."
    )


def load_raw_dataframe():
    if not os.path.exists(config.YIELD_CSV_PATH):
        raise FileNotFoundError(
            f"Yield dataset not found at {config.YIELD_CSV_PATH}. "
            "Place your Kaggle crop-yield CSV there (or update YIELD_CSV_PATH in src/config.py)."
        )
    return pd.read_csv(config.YIELD_CSV_PATH)


def build_feature_lists(df, target_col):
    available_cols = [c for c in df.columns if c != target_col]

    cat_cols = [c for c in config.YIELD_CATEGORICAL_COLUMNS if c in available_cols]
    num_cols = [c for c in config.YIELD_NUMERIC_COLUMNS if c in available_cols]

    # anything left over that looks numeric gets auto-included too, so the
    # pipeline still uses your full feature set even if your CSV's column
    # names don't match the defaults in config.py at all.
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
    y = df[target_col].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.YIELD_TEST_SIZE, random_state=config.YIELD_SEED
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

    os.makedirs(config.YIELD_MODELS_DIR, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    with open(FEATURE_META_PATH, "w") as f:
        json.dump({
            "categorical_columns": cat_cols,
            "numeric_columns": num_cols,
            "target_column": target_col,
        }, f, indent=2)

    return X_train_enc, X_test_enc, y_train.values, y_test.values, cat_cols, num_cols


def load_preprocessor():
    if not os.path.exists(PREPROCESSOR_PATH):
        return None, None
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    with open(FEATURE_META_PATH, "r") as f:
        meta = json.load(f)
    return preprocessor, meta
