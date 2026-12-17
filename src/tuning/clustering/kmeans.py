"""Tune KMeans on the full cleaned dataset.

    python -m src.tuning.clustering.kmeans
"""

import matplotlib

# "Agg" is Matplotlib's file-only drawing engine (no window).
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from src.tuning.clustering.common import (
    MAX_CLUSTERS,
    OUTPUT_DIR,
    RANDOM_STATE,
    compare_with_baseline,
    grid_search,
    load_data,
    save_results,
    select_best,
)

BASELINE = {"n_clusters": 8, "init": "k-means++", "n_init": 10}
SPACE = {
    "n_clusters": list(range(2, MAX_CLUSTERS + 1)),
    "init": ["k-means++", "random"],
    "n_init": [10, 20],
}


def build_model(**params):
    return KMeans(random_state=RANDOM_STATE, **params)


def plot_selection(scores_per_setting, best, n_rows, path):
    """Show how the three scores change with the number of clusters."""
    same_init = scores_per_setting["init"] == best["init"]
    same_n_init = scores_per_setting["n_init"] == best["n_init"]
    rows = scores_per_setting[same_init & same_n_init]
    titles = {
        "inertia": "Inertia (look for the bend)",
        "silhouette": "Silhouette (higher is better)",
        "davies_bouldin": "Davies-Bouldin (lower is better)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (column, title) in zip(axes, titles.items()):
        ax.plot(rows["n_clusters"], rows[column], color="#257de0", marker="o")
        ax.axvline(best["n_clusters"], color="#666666", linestyle="--")
        ax.set(title=title, xlabel="Number of clusters (dashed = selected)")
        ax.grid(color="#e7e7e7")
        ax.set_axisbelow(True)
    fig.suptitle(f"KMeans ({n_rows:,} bookings): choosing the number of clusters", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    _, Z, preprocessor = load_data()
    scores_per_setting = grid_search(build_model, SPACE, Z)
    best = select_best(scores_per_setting, SPACE)

    model, comparison = compare_with_baseline(build_model, BASELINE, best, Z)
    save_results("kmeans", scores_per_setting, comparison, preprocessor, model)
    plot_selection(scores_per_setting, best, len(Z), OUTPUT_DIR / "clustering_kmeans_full_selection.png")


if __name__ == "__main__":
    main()
