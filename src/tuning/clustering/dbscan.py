"""Tune DBSCAN on the full cleaned dataset.

    python -m src.tuning.clustering.dbscan
"""

from pathlib import Path

import matplotlib

# "Agg" is Matplotlib's file-only drawing engine (no window).
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from src.tuning.clustering.common import (
    fit_and_score,
    grid_search,
    load_data,
    select_best,
)

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs"

BASELINE = {"eps": 0.5, "min_samples": 5}
# At eps=0.3 the data breaks into many tiny clusters; by 1.5 nearly all of it
# merges into one. The k-distance plot shows the same range.
SPACE = {
    "eps": [0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5],
    "min_samples": [5, 10, 20, 50, 100, 150, 200, 300],
}


def build_model(**params):
    return DBSCAN(n_jobs=-1, **params)


def plot_k_distance(Z, best, path):
    """Show how far each booking is from its k-th nearest neighbour."""
    k = best["min_samples"]
    # A booking counts as its own first neighbour, the same as in DBSCAN.
    neighbours = NearestNeighbors(n_neighbors=k, n_jobs=-1).fit(Z)
    distances, _ = neighbours.kneighbors(Z)
    farthest = np.sort(distances[:, -1])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhspan(SPACE["eps"][0], SPACE["eps"][-1], color="#efefef", label="eps range searched")
    ax.plot(np.linspace(0, 100, len(Z)), farthest, color="#257de0", label=f"k = {k}")
    ax.axhline(best["eps"], color="#666666", linestyle="--", label=f"selected eps = {best['eps']}")
    ax.set(
        title=f"DBSCAN ({len(Z):,} bookings): k-distance plot for choosing eps",
        xlabel="Bookings sorted by distance (%)",
        ylabel=f"Distance to neighbour number {k}",
        ylim=(0, 3),
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    _, Z, _ = load_data()
    scores_per_setting = grid_search(build_model, SPACE, Z)
    best = select_best(scores_per_setting, SPACE)

    for name, params in (("baseline", BASELINE), ("tuned", best)):
        _, scores = fit_and_score(build_model, params, Z)
        print(
            f"{name}: {params} silhouette={scores['silhouette']:.3f} "
            f"davies_bouldin={scores['davies_bouldin']:.3f} "
            f"clusters={scores['n_clusters_found']} noise={scores['noise_share']:.1%}"
        )

    OUTPUT_DIR.mkdir(exist_ok=True)
    plot_k_distance(Z, best, OUTPUT_DIR / "clustering_dbscan_full_k_distance.png")
    return scores_per_setting, best


if __name__ == "__main__":
    main()
