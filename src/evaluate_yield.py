"""
Evaluate/compare all trained Crop Yield Prediction models.
Produces:
    reports/yield_model_comparison.csv
    reports/yield_model_comparison.png   (R2 bar chart)
    reports/<model>_actual_vs_predicted.png

Usage:
    python -m src.evaluate_yield
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src import config
from src.yield_preprocessing import get_train_test_split


def main():
    X_train, X_test, y_train, y_test, cat_cols, num_cols = get_train_test_split()

    rows = []
    for model_key, info in config.YIELD_MODEL_REGISTRY.items():
        ckpt_path = os.path.join(config.YIELD_MODELS_DIR, info["filename"])
        if not os.path.exists(ckpt_path):
            print(f"Skipping {model_key}: no saved checkpoint. Train it first.")
            continue

        model = joblib.load(ckpt_path)
        preds = model.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        rows.append({"Model": model_key, "RMSE": rmse, "MAE": mae, "MSE": mse, "R2": r2})

        # Actual vs Predicted scatter
        plt.figure(figsize=(6, 6))
        plt.scatter(y_test, preds, alpha=0.4, color="#388E3C")
        lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
        plt.plot(lims, lims, "r--", linewidth=1)
        plt.xlabel("Actual Yield")
        plt.ylabel("Predicted Yield")
        plt.title(f"{model_key} — Actual vs Predicted")
        plt.tight_layout()
        out_path = os.path.join(config.REPORTS_DIR, f"{model_key}_actual_vs_predicted.png")
        plt.savefig(out_path, dpi=150)
        plt.close()

    if not rows:
        print("No trained models found. Run src/train_yield_model.py first.")
        return

    df = pd.DataFrame(rows).sort_values("R2", ascending=False)
    csv_path = os.path.join(config.REPORTS_DIR, "yield_model_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n{df.to_string(index=False)}\n")
    print(f"Saved comparison table to {csv_path}")

    plt.figure(figsize=(7, 5))
    plt.bar(df["Model"], df["R2"], color="#2E7D32")
    plt.ylabel("R² Score")
    plt.title("Crop Yield Prediction — Model Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()
    chart_path = os.path.join(config.REPORTS_DIR, "yield_model_comparison.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved comparison chart to {chart_path}")


if __name__ == "__main__":
    main()
