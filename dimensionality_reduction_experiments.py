
"""Compare selected baseline models with original and PCA features.

All comparisons use the same training and validation splits.
The test set is reserved for final evaluation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBRegressor

from src.dimensionality_reduction import (
    build_pca_model_pipeline,
    pca_variance_report,
)
from src.model_data import build_model_pipeline, prepare_splits


RANDOM_STATE = 42
PCA_VARIANCE = 0.95


def get_models():
    """Return the four selected baseline models."""

    return {
        "regression": {
            "Linear Regression": LinearRegression(),
            "XGBoost": XGBRegressor(
                n_estimators=100,
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
            ),
        },
        "classification": {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
            "KNN": KNeighborsClassifier(),
        },
    }


def evaluate_regression(y_true, predictions):
    """Calculate regression metrics."""
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions),
    }


def evaluate_classification(y_true, predictions, probabilities):
    """Calculate classification metrics."""
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
    }


def run_experiments():
    results = []

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    for task in ("regression", "classification"):
        print("\n" + "=" * 60)
        print(f"{task.upper()} EXPERIMENTS")
        print("=" * 60)

        train_data, val_data, _ = prepare_splits(task)

        X_train, y_train, _ = train_data
        X_val, y_val, _ = val_data

        # Calculate explained variance using training data only.
        variance_report = pca_variance_report(X_train, task)

        variance_path = output_dir / f"pca_variance_{task}.csv"
        variance_report.to_csv(variance_path, index=False)

        cumulative = variance_report[
            "cumulative_explained_variance"
        ].to_numpy()

        selected_components = int(
            np.argmax(cumulative >= PCA_VARIANCE) + 1
        )

        actual_variance = cumulative[selected_components - 1]

        print(
            f"PCA components for {PCA_VARIANCE:.0%} variance: "
            f"{selected_components}"
        )
        print(f"Actual cumulative variance: {actual_variance:.4f}")

        for model_name, estimator in get_models()[task].items():

            for representation in ("original", "pca"):

                # Give every experiment a fresh estimator.
                current_estimator = clone(estimator)

                if representation == "original":
                    pipeline = build_model_pipeline(
                        task,
                        current_estimator,
                    )
                else:
                    pipeline = build_pca_model_pipeline(
                        task,
                        current_estimator,
                        n_components=PCA_VARIANCE,
                    )

                # Fit only on the training split.
                pipeline.fit(X_train, y_train)

                # Evaluate on the validation split.
                predictions = pipeline.predict(X_val)

                if task == "regression":
                    metrics = evaluate_regression(
                        y_val,
                        predictions,
                    )
                else:
                    probabilities = pipeline.predict_proba(X_val)[:, 1]

                    metrics = evaluate_classification(
                        y_val,
                        predictions,
                        probabilities,
                    )

                results.append(
                    {
                        "task": task,
                        "model": model_name,
                        "features": representation,
                        "pca_variance_target": (
                            PCA_VARIANCE
                            if representation == "pca"
                            else np.nan
                        ),
                        "pca_components": (
                            selected_components
                            if representation == "pca"
                            else np.nan
                        ),
                        **metrics,
                    }
                )

                print(f"\n{model_name} - {representation}")

                for metric, value in metrics.items():
                    print(f"{metric}: {value:.4f}")

    results_df = pd.DataFrame(results)

    # This overwrites the previous PCA results, removing the old SGD rows.
    output_path = output_dir / "pca_experiment_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL VALIDATION RESULTS")
    print("=" * 60)
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path}")

    return results_df


if __name__ == "__main__":
    run_experiments()
