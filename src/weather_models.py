"""
Classifier builders for Weather-Based Farming Recommendation.
Three options, matching the UI's radio selection:
    - LightGBM
    - Random Forest
    - XGBoost
"""

from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src import config


def build_classifier(model_key, num_classes):
    if model_key == "LightGBM":
        return LGBMClassifier(
            n_estimators=300,
            max_depth=-1,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.WEATHER_SEED,
            n_jobs=-1,
        )
    if model_key == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=config.WEATHER_SEED,
            n_jobs=-1,
        )
    if model_key == "XGBoost":
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=num_classes,
            random_state=config.WEATHER_SEED,
            eval_metric="mlogloss",
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model_key: {model_key}")
