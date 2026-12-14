"""Shared prediction and result helpers for clustering models."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
from scipy.cluster.hierarchy import linkage
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import load_model, prediction_features  # noqa: E402

MAX_EVAL_ROWS = 5000


def predict_with_clustering(
    name, pred_set, model_suffix, artifact_dir, data_dir
):
    """Load a clustering artifact and predict on a split or raw CSV."""
    pipeline = load_model(artifact_dir / f"{name}_{model_suffix}.joblib")
    features = prediction_features(pred_set, "clustering", data_dir)

    y_pred = pipeline.predict(features)
    print(y_pred)
    return y_pred


def show_results(
    pipeline,
    X_train,
    max_eval_rows=MAX_EVAL_ROWS,
    name="kmeans",
    model_suffix="kmeans",
    dendrogram=False,
):
    """Show clustering metrics and a PCA visualization."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_processed = preprocessor.transform(X_train)
    labels = model.labels_

    if len(X_processed) > max_eval_rows:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_processed), size=max_eval_rows, replace=False)
        X_eval, labels_eval = X_processed[idx], labels[idx]
    else:
        X_eval, labels_eval = X_processed, labels

    n_labels = len(np.unique(labels_eval))
    if n_labels > 1:
        sil = silhouette_score(X_eval, labels_eval)
        dbi = davies_bouldin_score(X_eval, labels_eval)
    else:
        sil = np.nan
        dbi = np.nan

    print(f"Silhouette: {sil:.3f}")
    print(f"Davies-Bouldin: {dbi:.3f}")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_eval)
    cluster_centers = getattr(model, "cluster_centers_", None)
    centroids_pca = (
        pca.transform(cluster_centers) if cluster_centers is not None else None
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    unique_labels = np.unique(labels_eval)
    cmap = plt.get_cmap("viridis", len(unique_labels))

    ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels_eval,
        cmap=cmap,
        alpha=0.6,
        edgecolors="w",
        linewidths=0.5,
    )

    if centroids_pca is not None:
        ax.scatter(
            centroids_pca[:, 0],
            centroids_pca[:, 1],
            marker="X",
            s=250,
            c="red",
            edgecolors="black",
            label="Centroids",
        )

    norm = plt.Normalize(vmin=labels_eval.min(), vmax=labels_eval.max())
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=cmap(norm(i)),
            markersize=8,
            label=f"Cluster {i}",
        )
        for i in unique_labels
    ]
    if centroids_pca is not None:
        centroid_handle = plt.Line2D(
            [0],
            [0],
            marker="X",
            color="w",
            markerfacecolor="red",
            markeredgecolor="black",
            markersize=10,
            label="Centroids",
        )
        legend_handles.append(centroid_handle)

    ax.set_title(f"{model.__class__.__name__} Clusters Visualized via PCA")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} Variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} Variance)")

    ax.legend(handles=legend_handles, loc="best")
    ax.grid(True, linestyle="--", alpha=0.5)
    output_dir = Path(__file__).resolve().parents[2] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / f"{name}_{model_suffix}_pca.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved PCA cluster plot to {plot_path}")

    if dendrogram:
        linkage_matrix = linkage(X_eval, method="ward")
        fig, ax = plt.subplots(figsize=(12, 7))
        scipy_dendrogram(linkage_matrix, ax=ax)
        ax.set_title(f"{model.__class__.__name__} Dendrogram")
        ax.set_xlabel("Sample index")
        ax.set_ylabel("Distance")
        dendrogram_path = output_dir / f"{name}_{model_suffix}_dendrogram.png"
        fig.savefig(dendrogram_path, dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)
        print(f"Saved dendrogram plot to {dendrogram_path}")
