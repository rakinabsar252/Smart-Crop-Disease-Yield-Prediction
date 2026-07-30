"""
Classifier builders for Fertilizer Recommendation.
Four options, matching the UI's radio selection:
    - Random Forest
    - XGBoost
    - SVM
    - KNN
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from src import config


def build_classifier(model_key, num_classes):
    if model_key == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=config.FERTILIZER_SEED,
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
            random_state=config.FERTILIZER_SEED,
            eval_metric="mlogloss",
            n_jobs=-1,
        )
    if model_key == "SVM":
        return SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            random_state=config.FERTILIZER_SEED,
        )
    if model_key == "KNN":
        return KNeighborsClassifier(n_neighbors=5, weights="distance")
    raise ValueError(f"Unknown model_key: {model_key}")
