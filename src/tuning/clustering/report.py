"""Describe the tuned clusters: comparison table, profiles and 2D maps.

Run the three tuning scripts first; this only reads what they saved.

    python -m src.tuning.clustering.report
"""

import math

import matplotlib

# "Agg" is Matplotlib's file-only drawing engine (no window).
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.model_data import load_model
from src.tuning.clustering.common import ARTIFACT_DIR, OUTPUT_DIR, load_data, sample_rows

MODELS = {"kmeans": "KMeans", "agglomerative": "Agglomerative", "dbscan": "DBSCAN"}

# Our reading of the profiles. Retraining can renumber the clusters, so check
# these against the profile table if a model changes.
NAMES = {
    "kmeans": {
        0: "Pricier adult trips",
        1: "Short online stays",
        2: "Long stays",
        3: "Direct bookers",
        4: "Group-linked bookings",
        5: "Very early group bookings",
        6: "Higher-priced families",
        7: "Corporate regulars",
        8: "Offline travel agents",
        9: "Online early planners",
        10: "Longer online stays",
    },
    "agglomerative": {
        0: "Pricier online trips",
        1: "Online early planners",
        2: "Direct bookers",
        3: "Group-linked bookings",
        4: "Cheaper online stays",
        5: "Long stays",
        6: "Offline travel agents",
        7: "Higher-priced families",
        8: "Very early group bookings",
        9: "Corporate regulars",
    },
    # DBSCAN's clusters are each one market segment plus one customer type.
    "dbscan": {
        -1: "Noise",
        0: "Online travel agents",
        1: "Group segment parties",
        2: "Offline travel agents",
        3: "Online parties",
        4: "Direct bookers",
        5: "Offline parties",
        6: "Corporate regulars",
        7: "Online contracts",
        8: "Corporate parties",
    },
}


def most_common(column):
    """Return the most frequent value with its share, e.g. 'Direct (98%)'."""
    shares = column.astype(str).value_counts(normalize=True)
    return f"{shares.index[0]} ({shares.iloc[0]:.0%})"


def profile_clusters(X, labels):
    """One row per cluster, in the original units rather than scaled ones."""
    rows = []
    for cluster in np.unique(labels):
        group = X[labels == cluster]
        rows.append(
            {
                "cluster": cluster,  # -1 is DBSCAN noise
                "bookings": len(group),
                "share_pct": 100 * len(group) / len(X),
                "median_lead_time": group["LeadTime"].median(),
                "median_adr": group["ADR"].median(),
                "mean_nights": (group["StaysInWeekendNights"] + group["StaysInWeekNights"]).mean(),
                "mean_adults": group["Adults"].mean(),
                "with_children_pct": 100 * (group["Children"].fillna(0) + group["Babies"] > 0).mean(),
                "repeated_guest_pct": 100 * group["IsRepeatedGuest"].mean(),
                "top_market_segment": most_common(group["MarketSegment"]),
                "top_customer_type": most_common(group["CustomerType"]),
            }
        )
    return pd.DataFrame(rows).round(1)


def plot_pca(Z, labels, names, title, path):
    """Squash the 20 columns into 2 and highlight one cluster per panel."""
    pca = PCA(n_components=2)
    points = pca.fit_transform(Z)
    shown = sample_rows(len(Z), 10_000)
    points, shown_labels = points[shown], labels[shown]

    clusters = np.unique(labels)
    n_rows = math.ceil(len(clusters) / 4)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.2 * n_rows), sharex=True, sharey=True)
    for ax in axes.flat[len(clusters) :]:
        ax.set_visible(False)
    for ax, cluster in zip(axes.flat, clusters):
        inside = shown_labels == cluster
        ax.scatter(*points[~inside].T, s=3, color="#d9d9d9", linewidths=0)
        ax.scatter(*points[inside].T, s=5, color="#257de0", linewidths=0)
        ax.set_title(f"{cluster}: {names[cluster]} ({(labels == cluster).mean():.1%})", fontsize=10)
    kept = pca.explained_variance_ratio_.sum()
    fig.suptitle(f"{title}: 2D PCA map (shows {kept:.0%} of the variance)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def main():
    X, Z, _ = load_data()
    comparisons, profiles = [], []
    for name, title in MODELS.items():
        labels = load_model(ARTIFACT_DIR / f"tuned_{name}.joblib").named_steps["model"].labels_

        comparison = pd.read_csv(OUTPUT_DIR / f"clustering_{name}_baseline_vs_tuned.csv")
        comparison.insert(0, "model", title)
        comparisons.append(comparison)

        profile = profile_clusters(X, labels)
        profile.insert(0, "model", title)
        profile.insert(2, "name", profile["cluster"].map(NAMES[name]))
        profiles.append(profile)

        plot_pca(Z, labels, NAMES[name], title, OUTPUT_DIR / f"clustering_{name}_full_pca.png")

    pd.concat(comparisons).to_csv(OUTPUT_DIR / "clustering_all_models_baseline_vs_tuned.csv", index=False)
    pd.concat(profiles).to_csv(OUTPUT_DIR / "clustering_profiles.csv", index=False)
    print(pd.concat(profiles).to_string(index=False))


if __name__ == "__main__":
    main()
