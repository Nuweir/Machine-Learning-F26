"""Optuna tuning for the project's RandomForestRegressor ADR baseline."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import build_model_pipeline, prepare_splits  # noqa: E402


def _estimator(**params):
    return RandomForestRegressor(random_state=42, n_jobs=-1, **params)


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
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=100),
            "max_depth": trial.suggest_categorical(
                "max_depth", [None, 10, 20, 30]
            ),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_float("max_features", 0.5, 1.0),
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
        "Random Forest baseline": _estimator(n_estimators=100),
        "Random Forest Optuna": _estimator(**study.best_params),
    }
    records = []
    fitted = {}
    for label, estimator in models.items():
        pipeline = build_model_pipeline("regression", estimator)
        pipeline.fit(X_train, y_train)
        fitted[label] = pipeline
        for split, X, y in (("validation", X_val, y_val), ("test", X_test, y_test)):
            records.extend(
                {"model": label, "split": split, "metric": k, "value": float(v)}
                for k, v in _metrics(y, pipeline.predict(X)).items()
            )

    output_dir = Path(output_dir or ROOT / "outputs" / "optuna_runs")
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    results.to_csv(output_dir / "random_forest_metrics.csv", index=False)
    study.trials_dataframe().to_csv(
        output_dir / "random_forest_optuna_trials.csv", index=False
    )
    dump(fitted["Random Forest Optuna"], output_dir / "random_forest_optuna.joblib")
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
