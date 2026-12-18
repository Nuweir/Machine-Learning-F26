"""K-Nearest Neighbours classifier using the shared preprocessing pipeline."""

import sys
from pathlib import Path

from joblib import dump
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import (  # noqa: E402
    build_model_pipeline,
    fit_model,
    prepare_splits,
)
from src.Classification.general_classification_functions import (  # noqa: E402
    show_validation_results,
)

current_dir = Path(__file__).resolve().parent
artifact_dir = current_dir.resolve().parents[1] / "artifacts"
output_dir = current_dir.resolve().parents[1] / "outputs"


# Train a K-Nearest Neighbors Classifier with the Scikit-learn default parameters
def train_base_KNN(name, duplicate_weight=0.0, output_dir=None):
    return _train_knn(name, KNeighborsClassifier(), duplicate_weight, output_dir)


# Train a K-Nearest Neighbors Classifier with custom parameters
def train_parameterized_KNN(
    name,
    neighbors=5,
    weights="uniform",
    distance_metric="euclidean",
    power_parameter=2,
    duplicate_weight=0.0,
    output_dir=None,
):
    knn = KNeighborsClassifier(
        n_neighbors=neighbors,
        weights=weights,
        metric=distance_metric,
        p=power_parameter,
    )
    return _train_knn(name, knn, duplicate_weight, output_dir)


def _train_knn(name, knn, duplicate_weight, output_dir=None):
    train, val, _ = prepare_splits("classification", duplicate_weight)
    X_train, y_train, _ = train
    X_val, y_val, _ = val

    pipeline = build_model_pipeline("classification", knn)
    fit_model(pipeline, X_train, y_train)

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    show_validation_results(
        pipeline,
        y_val,
        y_pred,
        y_prob,
        X_train,
        y_train,
        cv=5,
        cv_scoring="accuracy",
        cv_label="Accuracy",
        plot_confusion_matrix=True,
        plot_title="KNN Confusion Matrix",
        name=name,
        model_suffix="knn",
        output_dir=output_dir,
    )

    # Save the preprocessing pipeline together with the trained model
    save_dir = Path(output_dir) if output_dir is not None else artifact_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, save_dir / f"{name}_knn.joblib")
    return pipeline


if __name__ == "__main__":
    train_base_KNN("B")
