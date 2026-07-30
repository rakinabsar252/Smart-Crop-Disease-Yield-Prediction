"""
Train all four Crop Yield Prediction models (XGBoost, CatBoost, LightGBM,
Random Forest) on your Kaggle CSV placed at datasets/crop_yield.csv
(path configurable via src/config.YIELD_CSV_PATH).

Usage (from the project root):
    python -m src.train_yield_model                       # trains all 4
    python -m src.train_yield_model --model XGBoost        # trains only one
"""

import os
import json
import argparse
import joblib
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src import config
from src.yield_preprocessing import get_train_test_split
from src.yield_models import build_regressor


def train_one_model(model_key, X_train, y_train, X_test, y_test):
    print(f"\n{'='*60}\nTraining {model_key}\n{'='*60}")
    model = build_regressor(model_key)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    mse = float(mean_squared_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    print(f"{model_key} -> RMSE: {rmse:.4f} | MAE: {mae:.4f} | MSE: {mse:.4f} | R2: {r2:.4f}")

    ckpt_path = os.path.join(config.YIELD_MODELS_DIR, config.YIELD_MODEL_REGISTRY[model_key]["filename"])
    joblib.dump(model, ckpt_path)
    print(f"Saved {model_key} model to {ckpt_path}")

    return {"rmse": rmse, "mae": mae, "mse": mse, "r2": r2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=list(config.YIELD_MODEL_REGISTRY.keys()) + ["all"],
        default="all",
        help="Which model to train. Default trains all four.",
    )
    args = parser.parse_args()

    X_train, X_test, y_train, y_test, cat_cols, num_cols = get_train_test_split()
    print(f"Training rows: {X_train.shape[0]} | Test rows: {X_test.shape[0]}")
    print(f"Categorical columns used: {cat_cols}")
    print(f"Numeric columns used: {num_cols}")

    targets = list(config.YIELD_MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    results = {}
    for model_key in targets:
        results[model_key] = train_one_model(model_key, X_train, y_train, X_test, y_test)

    metrics_path = os.path.join(config.REPORTS_DIR, "yield_model_metrics.json")
    # merge with any existing results so training one model doesn't wipe others
    existing = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            existing = json.load(f)
    existing.update(results)
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    print(f"\nSaved metrics summary to {metrics_path}")
    print("Run src/evaluate_yield.py for a formatted comparison table and plots.")


if __name__ == "__main__":
    main()
