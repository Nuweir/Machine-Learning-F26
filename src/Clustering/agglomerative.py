import sys
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.cluster import AgglomerativeClustering

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import (  # noqa: E402
    build_model_pipeline,
    fit_model,
    prepare_clustering_data,
)
from src.Clustering.general_clustering_functions import (  # noqa: E402
    MAX_EVAL_ROWS,
    show_results,
)

current_dir = Path(__file__).resolve().parent
artifact_dir = current_dir.resolve().parents[1] / "artifacts"


def train_base_Agglomerative(name, duplicate_weight=0.0, output_dir=None):
    return _train_agglomerative(
        name,
        AgglomerativeClustering(n_clusters=3),
        duplicate_weight,
        output_dir,
    )


def train_parameterized_Agglomerative(
    name,
    n_clusters=3,
    metric="euclidean",
    linkage="ward",
    duplicate_weight=0.0,
    output_dir=None,
):
    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric=metric,
        linkage=linkage,
    )
    return _train_agglomerative(name, clustering, duplicate_weight, output_dir)


def _train_agglomerative(name, clustering, duplicate_weight, output_dir=None):
    X_full, _ = prepare_clustering_data(duplicate_weight)
    if len(X_full) > MAX_EVAL_ROWS:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_full), size=MAX_EVAL_ROWS, replace=False)
        X_full = X_full.iloc[idx]

    pipeline = build_model_pipeline("clustering", clustering)
    fit_model(pipeline, X_full)

    show_results(
        pipeline,
        X_full,
        name=name,
        model_suffix="agglomerative",
        dendrogram=False
    )

    save_dir = Path(output_dir) if output_dir is not None else artifact_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, save_dir / f"{name}_agglomerative.joblib")
    return pipeline


if __name__ == "__main__":
    train_base_Agglomerative("baseline")
