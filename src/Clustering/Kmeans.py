"""K-Means clustering using the shared preprocessing pipeline."""

import sys
from pathlib import Path

from joblib import dump
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import (  # noqa: E402
    build_model_pipeline,
    fit_model,
    prepare_clustering_data,
)
from src.Clustering.general_clustering_functions import (  # noqa: E402
    show_results,
)

current_dir = Path(__file__).resolve().parent
artifact_dir = current_dir.resolve().parents[1] / "artifacts"

# Train a K-Means Clustering model with custom parameters
def train_parameterized_KMeans(
    name,
    n_clusters=3,
    init="random",
    n_init=10,
    max_iter=300,
    tol=1e-4,
    random_state=42,
    duplicate_weight=0.0,
    output_dir=None,
):
    kmeans = KMeans(
        n_clusters=n_clusters,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )
    return _train_kmeans(name, kmeans, duplicate_weight, output_dir)


def train_base_KMeans(name, duplicate_weight=0.0, output_dir=None):
    return _train_kmeans(
        name, KMeans(random_state=42, n_init=10), duplicate_weight, output_dir
    )


def _train_kmeans(name, kmeans, duplicate_weight, output_dir=None):
    X_full, w_full = prepare_clustering_data(duplicate_weight)

    pipeline = build_model_pipeline("clustering", kmeans)
    fit_model(
        pipeline,
        X_full,
        sample_weight=w_full if duplicate_weight else None,
    )

    show_results(pipeline, X_full, name=name, dendrogram=False)

    # Save the preprocessing pipeline together with the trained model
    save_dir = Path(output_dir) if output_dir is not None else artifact_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, save_dir / f"{name}_kmeans.joblib")
    return pipeline


# Load an artifact and make predictions on a new dataset
if __name__ == "__main__":
    train_base_KMeans("A")
