"""
Train all four Fertilizer Recommendation models (Random Forest, XGBoost,
SVM, KNN) on your Kaggle CSV placed at datasets/fertilizer.csv
(path configurable via src/config.FERTILIZER_CSV_PATH).

Usage (from the project root):
    python -m src.train_fertilizer_model                       # trains all 4
    python -m src.train_fertilizer_model --model XGBoost        # trains only one
"""

import os
import json
import argparse
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src import config
from src.fertilizer_preprocessing import get_train_test_split
from src.fertilizer_models import build_classifier


def train_one_model(model_key, X_train, y_train, X_test, y_test, num_classes):
    print(f"\n{'='*60}\nTraining {model_key}\n{'='*60}")
    model = build_classifier(model_key, num_classes)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))

    print(f"{model_key} -> Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

    ckpt_path = os.path.join(config.FERTILIZER_MODELS_DIR, config.FERTILIZER_MODEL_REGISTRY[model_key]["filename"])
    joblib.dump(model, ckpt_path)
    print(f"Saved {model_key} model to {ckpt_path}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=list(config.FERTILIZER_MODEL_REGISTRY.keys()) + ["all"],
        default="all",
        help="Which model to train. Default trains all four.",
    )
    args = parser.parse_args()

    X_train, X_test, y_train, y_test, cat_cols, num_cols, label_encoder = get_train_test_split()
    num_classes = len(label_encoder.classes_)
    print(f"Training rows: {X_train.shape[0]} | Test rows: {X_test.shape[0]} | Classes: {list(label_encoder.classes_)}")
    print(f"Categorical columns used: {cat_cols}")
    print(f"Numeric columns used: {num_cols}")

    targets = list(config.FERTILIZER_MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    results = {}
    for model_key in targets:
        results[model_key] = train_one_model(model_key, X_train, y_train, X_test, y_test, num_classes)

    metrics_path = os.path.join(config.REPORTS_DIR, "fertilizer_model_metrics.json")
    existing = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            existing = json.load(f)
    existing.update(results)
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    print(f"\nSaved metrics summary to {metrics_path}")
    print("Run src/evaluate_fertilizer.py for a formatted comparison table and confusion matrices.")


if __name__ == "__main__":
    main()
