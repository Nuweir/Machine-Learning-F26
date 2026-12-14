"""Shared prediction and validation helpers for regression models."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from src.model_data import load_model, prediction_features


def predict_with_regression(
    name, pred_set, model_suffix, artifact_dir, data_dir
):
    """Load a regression artifact and predict on a split or raw CSV."""
    pipeline = load_model(artifact_dir / f"{name}_{model_suffix}.joblib")
    features = prediction_features(pred_set, "regression", data_dir)

    y_pred = pipeline.predict(features)
    print(y_pred)
    return y_pred


def show_validation_results(
    pipeline,
    y_val,
    y_pred,
    X_train,
    y_train,
    cv,
    *,
    model_label="LinearRegression",
    cv_splitter=None,
):
    """Report regression validation and cross-validation results."""
    mae = mean_absolute_error(y_val, y_pred)
    mse = mean_squared_error(y_val, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_val, y_pred)

    print(f"Validation Set Regression Metrics ({model_label}):")
    print(f"MAE:  {mae:.4f}")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}\n")

    if cv_splitter is None:
        cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv_splitter, scoring="r2"
    )
    print(f"Cross-Validation Results ({cv}-Fold)")
    print(f"CV R2 Scores: {cv_scores}")
    print(
        f"Mean CV R2:   {cv_scores.mean():.4f} "
        f"(+/- {cv_scores.std():.4f})\n"
    )
