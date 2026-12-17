"""Shared steps for tuning every clustering algorithm.

load_data -> grid_search (calls fit_and_score for each setting) -> select_best
-> compare_with_baseline -> save_results

IsCanceled is never used: the preprocessor keeps only CLUSTERING_FEATURES.
"""

import math
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from joblib import dump
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline

from src.model_data import prepare_clustering_data
from src.preprocessing.pipeline import build_preprocessor

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "outputs"
ARTIFACT_DIR = ROOT / "artifacts"
RANDOM_STATE = 42

# Silhouette compares every pair of rows, so it is measured on a fixed sample.
# Checked against all 52,319 rows for the main candidates: scores moved by at most
# 0.004 and the winners stayed the same, but each score took about 28 times longer.
SILHOUETTE_ROWS = 10_000

# Rules a result must pass to be selected. Without them, silhouette rewards
# useless answers such as one giant cluster plus a few outliers.
MAX_CLUSTERS = 15
# Tightened from 0.80 after a first run picked a result with 79.9% in one cluster.
MAX_LARGEST_SHARE = 0.70
MAX_NOISE_SHARE = 0.10


def load_data():
    """Return the bookings, their scaled/encoded version and the preprocessor."""
    X, _ = prepare_clustering_data()
    preprocessor = build_preprocessor("clustering")
    Z = np.asarray(preprocessor.fit_transform(X))
    return X, Z, preprocessor


def sample_rows(n_rows, size):
    """Pick the same random rows every time."""
    rng = np.random.default_rng(RANDOM_STATE)
    return rng.choice(n_rows, size=min(size, n_rows), replace=False)


def fit_and_score(build_model, params, Z):
    """Train one setting, score it and check it against our rules."""
    start = time.perf_counter()
    model = build_model(**params).fit(Z)
    seconds = time.perf_counter() - start

    labels = model.labels_
    kept = labels >= 0  # DBSCAN marks noise as -1, which is left out of the scores
    size_per_cluster = np.unique(labels[kept], return_counts=True)[1]
    scores = {
        "n_clusters_found": len(size_per_cluster),
        "noise_share": float(1 - kept.mean()), # .mean() of a True/False array is the share of True, here the non-noise share.
        "largest_share": float(size_per_cluster.max(initial=0) / len(labels)),
        "smallest_cluster": int(size_per_cluster.min()) if len(size_per_cluster) else 0,
        "silhouette": math.nan,
        "davies_bouldin": math.nan,
        "inertia": float(getattr(model, "inertia_", math.nan)),  # KMeans only
        "train_time_sec": seconds,
    }

    rows = sample_rows(len(Z), SILHOUETTE_ROWS)
    rows = rows[kept[rows]]
    if len(np.unique(labels[rows])) > 1:
        scores["silhouette"] = float(silhouette_score(Z[rows], labels[rows]))
        scores["davies_bouldin"] = float(davies_bouldin_score(Z[kept], labels[kept]))

    scores["valid"] = bool(
        2 <= len(size_per_cluster) <= MAX_CLUSTERS
        and scores["largest_share"] <= MAX_LARGEST_SHARE
        and scores["noise_share"] <= MAX_NOISE_SHARE
        and not math.isnan(scores["silhouette"])
    )
    return model, scores


def grid_search(build_model, space, Z):
    """Try every combination in `space`; return a table with one row for each."""
    results = []

    def objective(trial):
        params = {name: trial.suggest_categorical(name, space[name]) for name in space}
        _, scores = fit_and_score(build_model, params, Z)
        results.append({**params, **scores})
        if not scores["valid"]:
            raise optuna.TrialPruned()
        return scores["silhouette"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.GridSampler(space, seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    # GridSampler never repeats a combination, so this many trials covers them all.
    study.optimize(objective, n_trials=math.prod(len(v) for v in space.values()))
    return pd.DataFrame(results).sort_values(list(space)).reset_index(drop=True)


def select_best(scores_per_setting, space):
    """Highest silhouette to 3 decimals; ties go to the lower Davies-Bouldin."""
    valid = scores_per_setting[scores_per_setting["valid"]]
    if valid.empty:
        raise RuntimeError("No setting passed the selection rules")
    ranked = valid.assign(rounded=valid["silhouette"].round(3)).sort_values(
        ["rounded", "davies_bouldin"], ascending=[False, True], kind="stable"
    )
    return ranked[list(space)].astype(object).iloc[0].to_dict()


def compare_with_baseline(build_model, baseline, best, Z):
    """Train the baseline and the winner; return the winner and both scores."""
    rows = []
    for variant, params in (("baseline", baseline), ("tuned", best)):
        model, scores = fit_and_score(build_model, params, Z)
        settings = ", ".join(f"{name}={value}" for name, value in params.items())
        rows.append({"variant": variant, "settings": settings, "bookings": len(Z), **scores})
    comparison = pd.DataFrame(rows)
    columns = ["variant", "settings", "silhouette", "davies_bouldin", "n_clusters_found"]
    print(comparison[columns].round(3).to_string(index=False))
    return model, comparison


def save_results(name, scores_per_setting, comparison, preprocessor, model):
    """Save the score tables, and the winner together with its preprocessor."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    scores_per_setting.to_csv(OUTPUT_DIR / f"clustering_{name}_all_settings.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / f"clustering_{name}_baseline_vs_tuned.csv", index=False)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    dump(pipeline, ARTIFACT_DIR / f"tuned_{name}.joblib")
