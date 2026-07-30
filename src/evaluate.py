"""
Evaluate a trained disease-detection model on the held-out test split.
Produces:
    reports/<model>_classification_report.txt
    reports/<model>_confusion_matrix.png

Usage:
    python -m src.evaluate --model MobileNetV2
    python -m src.evaluate --model all
"""

import os
import json
import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src import config
from src.data_preprocessing import get_datasets


def evaluate_model(model_key, test_ds, class_names):
    ckpt_path = os.path.join(config.MODELS_DIR, config.MODEL_REGISTRY[model_key]["filename"])
    if not os.path.exists(ckpt_path):
        print(f"Skipping {model_key}: no saved checkpoint at {ckpt_path}. Train it first.")
        return None

    model = tf.keras.models.load_model(ckpt_path)

    y_true, y_pred = [], []
    for x, y in test_ds:
        preds = model.predict(x, verbose=0)
        y_true.extend(np.argmax(y.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, output_dict=True
    )
    report_text = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(f"\n{'='*60}\n{model_key} — Classification Report\n{'='*60}\n{report_text}")

    report_path = os.path.join(config.REPORTS_DIR, f"{model_key}_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(max(8, len(class_names) * 0.5), max(6, len(class_names) * 0.5)))
    sns.heatmap(cm, annot=False, cmap="Greens", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{model_key} — Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    cm_path = os.path.join(config.REPORTS_DIR, f"{model_key}_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")

    metrics = {
        "accuracy": report_dict["accuracy"],
        "precision": report_dict["weighted avg"]["precision"],
        "recall": report_dict["weighted avg"]["recall"],
        "f1": report_dict["weighted avg"]["f1-score"],
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=list(config.MODEL_REGISTRY.keys()) + ["all"],
        default="all",
    )
    args = parser.parse_args()

    _, _, test_ds, class_names = get_datasets()
    targets = list(config.MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    results = {}
    for model_key in targets:
        metrics = evaluate_model(model_key, test_ds, class_names)
        if metrics is not None:
            results[model_key] = metrics

    if results:
        metrics_path = os.path.join(config.REPORTS_DIR, "disease_model_metrics.json")
        existing = {}
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                existing = json.load(f)
        existing.update(results)
        with open(metrics_path, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"Saved metrics summary to {metrics_path}")


if __name__ == "__main__":
    main()
