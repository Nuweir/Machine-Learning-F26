"""Shared prediction and validation helpers for classification models."""

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score

from src.model_data import load_model, prediction_features


def predict_with_classification(
    name, pred_set, model_suffix, artifact_dir, data_dir
):
    """Load a classification artifact and predict on a split or raw CSV."""
    pipeline = load_model(artifact_dir / f"{name}_{model_suffix}.joblib")
    features = prediction_features(pred_set, "classification", data_dir)

    y_pred = pipeline.predict(features)
    print(y_pred)
    return y_pred


def show_validation_results(
    pipeline,
    y_val,
    y_pred,
    y_prob,
    X_train,
    y_train,
    cv,
    *,
    report_label=None,
    cv_scoring="roc_auc",
    cv_label="ROC-AUC",
    cv_splitter=None,
    include_pr_auc=False,
    plot_confusion_matrix=False,
    plot_title="Classification Confusion Matrix",
    name="classification",
    model_suffix="classification",
    output_dir=None,
):
    """Report classification validation and cross-validation results."""
    if report_label:
        print(f"Validation Classification Report ({report_label}):")
    else:
        print("Validation Classification Report:")
    print(classification_report(y_val, y_pred))

    roc_auc = roc_auc_score(y_val, y_prob)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    if include_pr_auc:
        pr_auc = average_precision_score(y_val, y_prob)
        print(f"PR-AUC Score:  {pr_auc:.4f}")
    print()

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv_splitter if cv_splitter is not None else cv,
        scoring=cv_scoring,
    )
    print(f"Cross-Validation Results ({cv}-Fold)")
    print(f"CV {cv_label} Scores: {cv_scores}")
    print(
        f"Mean CV {cv_label}:   "
        f"{cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})\n"
    )

    cm = confusion_matrix(y_val, y_pred)
    print("Confusion Matrix:\n", cm)

    if plot_confusion_matrix:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title(plot_title)
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_path = output_dir / f"{name}_{model_suffix}_cm.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.show()
        plt.close()
        print(f"Saved confusion matrix plot to {plot_path}")
