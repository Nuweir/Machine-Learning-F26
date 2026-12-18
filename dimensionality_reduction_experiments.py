"""Compare baseline models using original, PCA, and LDA features.

All comparisons use the same training and validation splits.
The test set is reserved for final evaluation.

PCA is evaluated for regression and classification.
LDA is evaluated for classification using Logistic Regression.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBRegressor

from src.dimensionality_reduction import (
    build_pca_model_pipeline,
    build_lda_model_pipeline,
    pca_variance_report,
)
from src.model_data import build_model_pipeline, prepare_splits

RANDOM_STATE = 42
PCA_VARIANCE = 0.95
LDA_COMPONENTS = 1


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
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(y_true, probabilities),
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

        # Calculate PCA explained variance using training data only.
        variance_report = pca_variance_report(X_train, task)

        variance_path = output_dir / f"pca_variance_{task}.csv"
        variance_report.to_csv(variance_path, index=False)

        # Plot cumulative explained variance.
        plt.figure(figsize=(9, 5))

        components = variance_report["component"]
        cumulative_variance = variance_report["cumulative_explained_variance"]

        plt.plot(
            components,
            cumulative_variance,
            marker=".",
            markersize=4,
            label="Cumulative explained variance",
        )

        plt.axhline(
            y=PCA_VARIANCE,
            linestyle="--",
            label=f"Target variance ({PCA_VARIANCE:.0%})",
        )

        plt.axvline(
            x=int(np.argmax(cumulative_variance.to_numpy() >= PCA_VARIANCE) + 1),
            linestyle=":",
            label="Selected components",
        )

        plt.xlabel("Number of principal components")
        plt.ylabel("Cumulative explained variance")
        plt.title(f"PCA Explained Variance - {task.capitalize()}")
        plt.ylim(0, 1.02)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plot_path = output_dir / f"pca_variance_{task}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()

        print(f"Variance plot saved to: {plot_path}")

        cumulative = variance_report["cumulative_explained_variance"].to_numpy()

        selected_components = int(np.argmax(cumulative >= PCA_VARIANCE) + 1)

        actual_variance = cumulative[selected_components - 1]

        print(
            f"PCA components for {PCA_VARIANCE:.0%} variance: " f"{selected_components}"
        )
        print(f"Actual cumulative variance: {actual_variance:.4f}")

        for model_name, estimator in get_models()[task].items():

            # All existing models are compared using original and PCA.
            representations = ["original", "pca"]

            # Add LDA only for Logistic Regression classification.
            if task == "classification" and model_name == "Logistic Regression":
                representations.append("lda")

            for representation in representations:

                current_estimator = clone(estimator)

                if representation == "original":
                    pipeline = build_model_pipeline(
                        task,
                        current_estimator,
                    )

                elif representation == "pca":
                    pipeline = build_pca_model_pipeline(
                        task,
                        current_estimator,
                        n_components=PCA_VARIANCE,
                    )

                else:
                    pipeline = build_lda_model_pipeline(
                        task,
                        current_estimator,
                        n_components=LDA_COMPONENTS,
                    )

                # Fit preprocessing and dimensionality reduction
                # using training data only.
                pipeline.fit(X_train, y_train)

                # Evaluate using the same validation split.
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
                            PCA_VARIANCE if representation == "pca" else np.nan
                        ),
                        "pca_components": (
                            selected_components if representation == "pca" else np.nan
                        ),
                        "lda_components": (
                            LDA_COMPONENTS if representation == "lda" else np.nan
                        ),
                        **metrics,
                    }
                )

                print(f"\n{model_name} - {representation}")

                for metric, value in metrics.items():
                    print(f"{metric}: {value:.4f}")

    results_df = pd.DataFrame(results)

    # Save the combined PCA and LDA experiment results separately.
    output_path = output_dir / "dimensionality_reduction_experiment_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL VALIDATION RESULTS")
    print("=" * 60)
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path}")

    return results_df


if __name__ == "__main__":
    run_experiments()
