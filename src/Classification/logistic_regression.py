import sys
from pathlib import Path

from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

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


def train_base_Logistic_Regression(
    name, duplicate_weight=0.0, extended=False
):
    include_judgment = (
        tuple(JUDGMENT_COLUMNS["classification"]) if extended else ()
    )
    return _train_logistic_regression(
        name,
        LogisticRegression(max_iter=1000, random_state=42),
        duplicate_weight,
        include_judgment,
    )


def train_parameterized_Logistic_Regression(
    name,
    C=1.0,
    max_iter=1000,
    class_weight=None,
    random_state=42,
    duplicate_weight=0.0,
    extended=False,
):
    include_judgment = (
        tuple(JUDGMENT_COLUMNS["classification"]) if extended else ()
    )
    clf = LogisticRegression(
        C=C,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
    )
    return _train_logistic_regression(
        name, clf, duplicate_weight, include_judgment
    )


def _train_logistic_regression(
    name, clf, duplicate_weight, include_judgment=()
):
    train, val, _ = prepare_splits("classification", duplicate_weight)
    X_train, y_train, w_train = train
    X_val, y_val, _ = val

    pipeline = build_model_pipeline(
        "classification",
        clf,
        include_judgment=include_judgment,
    )
    fit_model(
        pipeline,
        X_train,
        y_train,
        w_train if duplicate_weight else None,
    )

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]
    show_validation_results(
        pipeline, y_val, y_pred, y_prob, X_train, y_train, cv=5
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, artifact_dir / f"{name}_logreg.joblib")
    return pipeline


def predict_with_Logistic_Regression(name, pred_set="val"):
    pipeline = load_model(artifact_dir / f"{name}_logreg.joblib")
    features = prediction_features(pred_set, "classification", data_dir)

    y_pred = pipeline.predict(features)
    print(y_pred)
    return y_pred


def show_validation_results(pipeline, y_val, y_pred, y_prob, X_train, y_train, cv):
    print("Validation Classification Report (LogisticRegression):")
    print(classification_report(y_val, y_pred))

    roc_auc = roc_auc_score(y_val, y_prob)
    pr_auc = average_precision_score(y_val, y_prob)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score:  {pr_auc:.4f}\n")

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=skf, scoring="roc_auc"
    )
    print(f"Cross-Validation Results ({cv}-Fold)")
    print(f"CV ROC-AUC Scores: {cv_scores}")
    print(
        f"Mean CV ROC-AUC:   {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})\n"
    )

    cm = confusion_matrix(y_val, y_pred)
    print("Confusion Matrix:\n", cm)


if __name__ == "__main__":
    train_base_Logistic_Regression("baseline")
