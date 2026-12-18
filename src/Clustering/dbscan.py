import sys
from pathlib import Path

from joblib import dump
from sklearn.cluster import DBSCAN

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


def train_base_DBSCAN(name, duplicate_weight=0.0, output_dir=None):
    return _train_dbscan(
        name,
        DBSCAN(eps=0.5, min_samples=5, n_jobs=-1),
        duplicate_weight,
        output_dir,
    )


def train_parameterized_DBSCAN(
    name,
    eps=0.5,
    min_samples=5,
    metric="euclidean",
    duplicate_weight=0.0,
    output_dir=None,
):
    clustering = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric=metric,
        n_jobs=-1,
    )
    return _train_dbscan(name, clustering, duplicate_weight, output_dir)


def _train_dbscan(name, clustering, duplicate_weight, output_dir=None):
    X_full, _ = prepare_clustering_data(duplicate_weight)
    pipeline = build_model_pipeline("clustering", clustering)
    fit_model(pipeline, X_full)

    show_results(
        pipeline,
        X_full,
        name=name,
        model_suffix="dbscan"
    )

    save_dir = Path(output_dir) if output_dir is not None else artifact_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, save_dir / f"{name}_dbscan.joblib")
    return pipeline


if __name__ == "__main__":
    train_base_DBSCAN("baseline")
