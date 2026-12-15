"""Regenerate the comparison CSV and fitted best XGBoost pipeline.

Search choices are the already selected configurations from the Optuna and
GridSearchCV runs. The reported training time is the final full-training-split
pipeline fit (preprocessing included); it excludes hyperparameter search.
"""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import build_model_pipeline, prepare_splits  # noqa: E402


def _metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
    }


def _configurations():
    rf_optuna = {
        "n_estimators": 200,
        "max_depth": 30,
        "min_samples_split": 3,
        "min_samples_leaf": 2,
        "max_features": 0.6831809216468459,
    }
    rf_grid = {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 2,
    }
    xgb_optuna = {
        "n_estimators": 500,
        "max_depth": 10,
        "learning_rate": 0.0764136186923332,
        "subsample": 0.9687496940092467,
        "colsample_bytree": 0.6353970008207678,
        "min_child_weight": 2,
        "reg_lambda": 0.001516733,
        "reg_alpha": 0.01,
    }
    xgb_grid = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.3,
    }
    return [
        ("Linear Regression baseline", LinearRegression(), {}),
        (
            "Linear Regression Optuna",
            LinearRegression(fit_intercept=True, positive=False),
            {"fit_intercept": True, "positive": False},
        ),
        (
            "Linear Regression GridSearchCV",
            LinearRegression(fit_intercept=True, positive=False),
            {"fit_intercept": True, "positive": False},
        ),
        (
            "Random Forest baseline",
            RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            {"n_estimators": 100},
        ),
        (
            "Random Forest Optuna",
            RandomForestRegressor(random_state=42, n_jobs=-1, **rf_optuna),
            rf_optuna,
        ),
        (
            "Random Forest GridSearchCV",
            RandomForestRegressor(random_state=42, n_jobs=-1, **rf_grid),
            rf_grid,
        ),
        (
            "XGBoost baseline",
            XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1, n_estimators=100),
            {"n_estimators": 100},
        ),
        (
            "XGBoost Optuna",
            XGBRegressor(
                objective="reg:squarederror", random_state=42, n_jobs=-1,
                **xgb_optuna,
            ),
            xgb_optuna,
        ),
        (
            "XGBoost GridSearchCV",
            XGBRegressor(
                objective="reg:squarederror", random_state=42, n_jobs=-1,
                **xgb_grid,
            ),
            xgb_grid,
        ),
    ]


def main():
    train, validation, test = prepare_splits("regression")
    X_train, y_train, _ = train
    data_splits = (
        ("Validation", validation[0], validation[1]),
        ("Final test", test[0], test[1]),
    )
    rows = []
    best_xgb_pipeline = None

    for name, estimator, params in _configurations():
        pipeline = build_model_pipeline("regression", estimator)
        started = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = perf_counter() - started

        for split_name, X, y in data_splits:
            metrics = _metrics(y, pipeline.predict(X))
            rows.append(
                {
                    "Model": name,
                    "Split": split_name,
                    **metrics,
                    "Training time (seconds)": round(fit_seconds, 3),
                    "Hyperparameters": json.dumps(params, sort_keys=True),
                }
            )

        if name == "XGBoost Optuna":
            best_xgb_pipeline = pipeline

    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "regression_results.csv"
    pd.DataFrame(rows).to_csv(results_path, index=False)

    artifact_path = ROOT / "artifacts" / "best_regression_model.joblib"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    dump(best_xgb_pipeline, artifact_path)

    print(f"Wrote {results_path}")
    print(f"Saved tuned XGBoost pipeline to {artifact_path}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
