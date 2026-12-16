"""Tune Agglomerative clustering.

    python -m src.tuning.clustering.agglomerative --full   # all bookings, ~22 GB RAM
    python -m src.tuning.clustering.agglomerative          # sample of 5,000 bookings

The reported results use --full. The sample is a quick check for normal laptops;
its best number of clusters changes with the rows that happen to be drawn.
"""

import argparse
import tempfile
from functools import partial
from pathlib import Path

import matplotlib

# "Agg" is Matplotlib's file-only drawing engine (no window).
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

from src.tuning.clustering.common import (
    MAX_CLUSTERS,
    fit_and_score,
    grid_search,
    load_data,
    sample_rows,
    select_best,
)

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs"

# Needs the distance between every pair of bookings: 0.1 GB for this sample,
# but 11 GB for all 52,319 bookings (and SciPy makes a working copy).
SAMPLE_ROWS = 5_000

BASELINE = {"n_clusters": 3, "linkage": "ward"}
SPACE = {
    "n_clusters": list(range(2, MAX_CLUSTERS + 1)),
    "linkage": ["ward", "complete", "average"],
}


def build_model(**params):
    return AgglomerativeClustering(compute_full_tree=True, **params)


def plot_selection(scores_per_setting, best, n_rows, path):
    """Show silhouette for each linkage. Hollow points broke our constraints."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method, color in zip(SPACE["linkage"], ["#257de0", "#f47230", "#00b894"]):
        rows = scores_per_setting[scores_per_setting["linkage"] == method]
        fill = [color if valid else "white" for valid in rows["valid"]]
        ax.plot(rows["n_clusters"], rows["silhouette"], color=color, label=method)
        ax.scatter(rows["n_clusters"], rows["silhouette"], c=fill, edgecolors=color, zorder=3)
    ax.axvline(best["n_clusters"], color="#666666", linestyle="--")
    ax.set(
        title=f"Agglomerative ({n_rows:,} bookings): silhouette by linkage\n"
        "Hollow = not allowed as per constraints",
        xlabel=f"Number of clusters (dashed = best allowed result, {best['linkage']})",
        ylabel="Silhouette",
    )
    ax.grid(color="#e7e7e7")
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dendrogram(Z, best, path):
    """Draw the merge tree and where it is cut to get the chosen clusters."""
    tree = linkage(Z, method=best["linkage"])
    # Column 2 holds merge distances. Cut halfway between the two merges
    # on either side of the chosen number of clusters.
    k = best["n_clusters"]
    cut = (tree[-k, 2] + tree[-k + 1, 2]) / 2

    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(
        tree,
        truncate_mode="lastp",  # show only the last 40 groups, not 5,000 leaves
        p=40,
        ax=ax,
        color_threshold=0,
        above_threshold_color="#257de0",
        leaf_rotation=90,
    )
    ax.axhline(cut, color="#666666", linestyle="--")
    ax.set(
        title=f"Agglomerative ({len(Z):,} bookings): {best['linkage']} dendrogram "
        f"(dashed = cut into {k} clusters)",
        xlabel="Merged groups (number of bookings in brackets)",
        ylabel="Merge distance",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(full=False):
    _, Z, _ = load_data()
    if not full:
        Z = Z[sample_rows(len(Z), SAMPLE_ROWS)]

    # One merge tree per linkage gives every number of clusters, so scikit-learn
    # stores each tree in a temporary folder instead of rebuilding it 14 times.
    with tempfile.TemporaryDirectory() as folder:
        # Fancy syntax to force memory=folder onto the function as a parameter
        # The library handles creating the 3 different trees (one for each linkage hyperparameter) for us
        build_cached = partial(build_model, memory=folder)
        scores_per_setting = grid_search(build_cached, SPACE, Z)
        best = select_best(scores_per_setting, SPACE)

        for name, params in (("baseline", BASELINE), ("tuned", best)):
            _, scores = fit_and_score(build_cached, params, Z)
            print(
                f"{name}: {params} silhouette={scores['silhouette']:.3f} "
                f"davies_bouldin={scores['davies_bouldin']:.3f}"
            )

    OUTPUT_DIR.mkdir(exist_ok=True)
    prefix = f"clustering_agglomerative_{'full' if full else 'sample'}"
    plot_selection(scores_per_setting, best, len(Z), OUTPUT_DIR / f"{prefix}_selection.png")
    plot_dendrogram(Z, best, OUTPUT_DIR / f"{prefix}_dendrogram.png")
    return scores_per_setting, best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune Agglomerative clustering.")
    parser.add_argument("--full", action="store_true", help="use every booking (~22 GB RAM)")
    main(full=parser.parse_args().full)
