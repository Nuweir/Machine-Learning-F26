import sys
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import (  # noqa: E402
    build_model_pipeline,
    fit_model,
    load_model,
    prediction_features,
    prepare_splits,
)
from src.preprocessing.pipeline import JUDGMENT_COLUMNS  # noqa: E402

current_dir = Path(__file__).resolve().parent
data_dir = current_dir.resolve().parents[1] / "data"
artifact_dir = current_dir.resolve().parents[1] / "artifacts"


def train_base_Linear_Regression(
    name, duplicate_weight=0.0, extended=False
):
    include_judgment = (
        tuple(JUDGMENT_COLUMNS["regression"]) if extended else ()
    )
    return _train_linear_regression(
        name, LinearRegression(), duplicate_weight, include_judgment
    )


def _train_linear_regression(
    name, linear_regress, duplicate_weight, include_judgment=()
):
    train, val, _ = prepare_splits("regression", duplicate_weight)
    X_train, y_train, w_train = train
    X_val, y_val, _ = val

    pipeline = build_model_pipeline(
        "regression",
        linear_regress,
        include_judgment=include_judgment,
    )
    fit_model(
        pipeline,
        X_train,
        y_train,
        w_train if duplicate_weight else None,
    )

    y_pred = pipeline.predict(X_val)
    show_validation_results(pipeline, y_val, y_pred, X_train, y_train, 5)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, artifact_dir / f"{name}_lr.joblib")
    return pipeline


def predict_with_Linear_Regression(name, pred_set="val"):
    pipeline = load_model(artifact_dir / f"{name}_lr.joblib")
    features = prediction_features(pred_set, "regression", data_dir)

    y_pred = pipeline.predict(features)
    print(y_pred)
    return y_pred


def show_validation_results(pipeline, y_val, y_pred, X_train, y_train, cv):
    mae = mean_absolute_error(y_val, y_pred)
    mse = mean_squared_error(y_val, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_val, y_pred)

    print("Validation Set Regression Metrics (LinearRegression):")
    print(f"MAE:  {mae:.4f}")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}\n")

    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=kf, scoring="r2"
    )
    print(f"Cross-Validation Results ({cv}-Fold)")
    print(f"CV R2 Scores: {cv_scores}")
    print(f"Mean CV R2:   {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})\n")


if __name__ == "__main__":
    train_base_Linear_Regression("baseline")
