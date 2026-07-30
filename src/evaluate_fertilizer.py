"""
Evaluate/compare all trained Fertilizer Recommendation models.
Produces:
    reports/fertilizer_model_comparison.csv
    reports/fertilizer_model_comparison.png   (accuracy bar chart)
    reports/fert_<model>_confusion_matrix.png

Usage:
    python -m src.evaluate_fertilizer
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from src import config
from src.fertilizer_preprocessing import get_train_test_split


def main():
    X_train, X_test, y_train, y_test, cat_cols, num_cols, label_encoder = get_train_test_split()
    class_names = label_encoder.classes_

    rows = []
    for model_key, info in config.FERTILIZER_MODEL_REGISTRY.items():
        ckpt_path = os.path.join(config.FERTILIZER_MODELS_DIR, info["filename"])
        if not os.path.exists(ckpt_path):
            print(f"Skipping {model_key}: no saved checkpoint. Train it first.")
            continue

        model = joblib.load(ckpt_path)
        preds = model.predict(X_test)

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        rows.append({"Model": model_key, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1})

        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(max(6, len(class_names) * 0.6), max(5, len(class_names) * 0.6)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f"{model_key} — Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        out_path = os.path.join(config.REPORTS_DIR, f"fert_{model_key.replace(' ', '_')}_confusion_matrix.png")
        plt.savefig(out_path, dpi=150)
        plt.close()

    if not rows:
        print("No trained models found. Run src/train_fertilizer_model.py first.")
        return

    df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    csv_path = os.path.join(config.REPORTS_DIR, "fertilizer_model_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n{df.to_string(index=False)}\n")
    print(f"Saved comparison table to {csv_path}")

    plt.figure(figsize=(7, 5))
    plt.bar(df["Model"], df["Accuracy"], color="#388E3C")
    plt.ylabel("Accuracy")
    plt.title("Fertilizer Recommendation — Model Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()
    chart_path = os.path.join(config.REPORTS_DIR, "fertilizer_model_comparison.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved comparison chart to {chart_path}")


if __name__ == "__main__":
    main()
