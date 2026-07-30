"""
Aggregates saved metrics from all four modules for the Dashboard page.
Reads whatever metrics JSON files already exist in reports/ — modules that
haven't been trained/evaluated yet are simply reported as "not available"
rather than causing an error.
"""

import os
import json

from src import config

METRIC_FILES = {
    "Crop Disease Detection": {
        "path": os.path.join(config.REPORTS_DIR, "disease_model_metrics.json"),
        "primary_metric": "accuracy",
        "primary_label": "Accuracy",
    },
    "Crop Yield Prediction": {
        "path": os.path.join(config.REPORTS_DIR, "yield_model_metrics.json"),
        "primary_metric": "r2",
        "primary_label": "R² Score",
    },
    "Fertilizer Recommendation": {
        "path": os.path.join(config.REPORTS_DIR, "fertilizer_model_metrics.json"),
        "primary_metric": "accuracy",
        "primary_label": "Accuracy",
    },
    "Weather Recommendation": {
        "path": os.path.join(config.REPORTS_DIR, "weather_model_metrics.json"),
        "primary_metric": "accuracy",
        "primary_label": "Accuracy",
    },
}


def load_module_metrics():
    """
    Returns a dict keyed by module name:
        {
          "available": bool,
          "primary_metric": "accuracy" | "r2",
          "primary_label": "Accuracy" | "R² Score",
          "models": {model_name: {metric: value, ...}, ...},
          "best_model": str or None,
          "best_value": float or None,
        }
    """
    result = {}
    for module_name, info in METRIC_FILES.items():
        entry = {
            "available": False,
            "primary_metric": info["primary_metric"],
            "primary_label": info["primary_label"],
            "models": {},
            "best_model": None,
            "best_value": None,
        }

        if os.path.exists(info["path"]):
            with open(info["path"], "r") as f:
                models = json.load(f)
            if models:
                entry["available"] = True
                entry["models"] = models
                best_model = max(
                    models.items(), key=lambda kv: kv[1].get(info["primary_metric"], 0)
                )
                entry["best_model"] = best_model[0]
                entry["best_value"] = best_model[1].get(info["primary_metric"])

        result[module_name] = entry

    return result


def find_existing_charts():
    """Returns a dict of module -> list of existing comparison chart paths in reports/."""
    charts = {
        "Crop Yield Prediction": [],
        "Fertilizer Recommendation": [],
        "Weather Recommendation": [],
    }
    if not os.path.isdir(config.REPORTS_DIR):
        return charts

    for fname in os.listdir(config.REPORTS_DIR):
        full_path = os.path.join(config.REPORTS_DIR, fname)
        if fname == "yield_model_comparison.png":
            charts["Crop Yield Prediction"].append(full_path)
        elif fname == "fertilizer_model_comparison.png":
            charts["Fertilizer Recommendation"].append(full_path)
        elif fname == "weather_model_comparison.png":
            charts["Weather Recommendation"].append(full_path)
    return charts
