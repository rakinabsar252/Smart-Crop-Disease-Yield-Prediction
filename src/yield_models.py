"""
Regressor builders for Crop Yield Prediction.
Four options, matching the UI's radio selection:
    - XGBoost
    - CatBoost
    - LightGBM
    - Random Forest
"""

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from src import config


def build_regressor(model_key):
    if model_key == "XGBoost":
        return XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.YIELD_SEED,
            n_jobs=-1,
        )
    if model_key == "CatBoost":
        return CatBoostRegressor(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            random_seed=config.YIELD_SEED,
            verbose=False,
        )
    if model_key == "LightGBM":
        return LGBMRegressor(
            n_estimators=400,
            max_depth=-1,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.YIELD_SEED,
            n_jobs=-1,
        )
    if model_key == "Random Forest":
        return RandomForestRegressor(
            n_estimators=400,
            max_depth=None,
            random_state=config.YIELD_SEED,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model_key: {model_key}")
