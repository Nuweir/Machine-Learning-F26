"""Optuna tuning for the project's XGBRegressor ADR baseline."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import build_model_pipeline, prepare_splits  # noqa: E402


def _estimator(**params):
    return XGBRegressor(
        objective="reg:squarederror", random_state=42, n_jobs=-1, **params
    )


def _metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return {
        "MAE": mean_absolute_error(y, pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y, pred),
    }


def run(*, cv=5, trials=8, seed=42, output_dir=None):
    import optuna

    train, val, test = prepare_splits("regression")
    X_train, y_train, _ = train
    X_val, y_val, _ = val
    X_test, y_test, _ = test
    splitter = KFold(n_splits=cv, shuffle=True, random_state=seed)

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_categorical(
                "reg_alpha", [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0]
            ),
        }
        scores = []
        for tr, va in splitter.split(X_train):
            model = build_model_pipeline("regression", _estimator(**params))
            model.fit(X_train.iloc[tr], y_train.iloc[tr])
            pred = model.predict(X_train.iloc[va])
            scores.append(mean_squared_error(y_train.iloc[va], pred) ** 0.5)
        return float(np.mean(scores))

    study.optimize(objective, n_trials=trials)

    models = {
        "XGBoost baseline": _estimator(n_estimators=100),
        "XGBoost Optuna": _estimator(**study.best_params),
    }
    records = []
    fitted = {}
    fit_times = {}
    for label, estimator in models.items():
        pipeline = build_model_pipeline("regression", estimator)
        start = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_times[label] = perf_counter() - start
        fitted[label] = pipeline
        for split, X, y in (("validation", X_val, y_val), ("test", X_test, y_test)):
            records.extend(
                {
                    "model": label,
                    "split": split,
                    "metric": k,
                    "value": float(v),
                    "training_time_seconds": fit_times[label],
                }
                for k, v in _metrics(y, pipeline.predict(X)).items()
            )

    output_dir = Path(output_dir or ROOT / "outputs" / "optuna_runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    results.to_csv(output_dir / "xgboost_metrics.csv", index=False)
    study.trials_dataframe().to_csv(
        output_dir / "xgboost_optuna_trials.csv", index=False
    )
    artifact_path = ROOT / "artifacts" / "best_regression_model.joblib"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    dump(fitted["XGBoost Optuna"], artifact_path)
    print(f"Saved tuned XGBoost pipeline: {artifact_path}")
    print(f"Best CV RMSE: {study.best_value:.4f}; params={study.best_params}")
    print(results.to_string(index=False))
    return results, study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "optuna_runs")
    args = parser.parse_args()
    run(cv=args.cv, trials=args.trials, seed=args.seed, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
