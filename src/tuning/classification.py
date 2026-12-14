"""Hyperparameter tuning and evaluation for Task B (IsCanceled)."""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import build_model_pipeline, prepare_splits
from src.preprocessing.pipeline import JUDGMENT_COLUMNS

ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"
RANDOM_STATE = 42
SCORING = "roc_auc"
CV_SPLITS = 5


def model_specs(skip_knn=False):
    specs = [
        {
            "key": "logistic_regression",
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "search": "grid",
            "param_grid": {
                "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
                "model__class_weight": [None, "balanced"],
                "model__solver": ["lbfgs", "liblinear"],
            },
        },
        {
            "key": "decision_tree",
            "name": "Decision Tree",
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "search": "random",
            "n_iter": 30,
            "param_grid": {
                "model__max_depth": [5, 10, 15, 20, 30, None],
                "model__min_samples_split": [2, 10, 25, 50],
                "model__min_samples_leaf": [1, 5, 10, 20],
                "model__criterion": ["gini", "entropy"],
                "model__class_weight": [None, "balanced"],
            },
        },
        {
            "key": "knn",
            "name": "KNN",
            "estimator": KNeighborsClassifier(n_jobs=-1),
            "search": "random",
            "n_iter": 12,
            "param_grid": {
                "model__n_neighbors": [3, 5, 11, 21, 31, 51],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        },
    ]
    return [s for s in specs if not (skip_knn and s["key"] == "knn")]


def evaluate_split(pipeline, X, y):
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, y_prob)),
        "pr_auc": float(average_precision_score(y, y_prob)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }, cm


def run_baseline(spec, X_train, y_train, cv, include_judgment=()):
    pipeline = build_model_pipeline(
        "classification", clone(spec["estimator"]), include_judgment=include_judgment
    )
    t0 = time.perf_counter()
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1
    )
    pipeline.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    return pipeline, {
        "cv_roc_auc_mean": float(cv_scores.mean()),
        "cv_roc_auc_std": float(cv_scores.std()),
        "train_time_sec": float(elapsed),
        "best_params": "default",
    }


def run_tuning(spec, X_train, y_train, cv, include_judgment=()):
    pipeline = build_model_pipeline(
        "classification", clone(spec["estimator"]), include_judgment=include_judgment
    )
    if spec["search"] == "grid":
        search = GridSearchCV(
            pipeline,
            param_grid=spec["param_grid"],
            cv=cv,
            scoring=SCORING,
            n_jobs=-1,
            refit=True,
        )
    else:
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=spec["param_grid"],
            n_iter=spec["n_iter"],
            cv=cv,
            scoring=SCORING,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    best_idx = search.best_index_
    cv_std = float(search.cv_results_["std_test_score"][best_idx])
    clean_params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    return search.best_estimator_, {
        "cv_roc_auc_mean": float(search.best_score_),
        "cv_roc_auc_std": cv_std,
        "train_time_sec": float(elapsed),
        "best_params": json.dumps(clean_params, sort_keys=True),
    }


def save_confusion_matrix(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Not Canceled (0)", "Canceled (1)"]
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_comparison_plot(df, path):
    val_df = df[df["split"] == "validation"].copy()
    models = list(val_df["model"].drop_duplicates())
    base = val_df[val_df["variant"] == "baseline"].set_index("model")
    tuned = val_df[val_df["variant"] == "tuned"].set_index("model")

    x = np.arange(len(models))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for ax, metric, label in (
        (axes[0], "roc_auc", "ROC-AUC"),
        (axes[1], "f1", "F1-Score"),
    ):
        b_vals = [base.loc[m, metric] for m in models]
        t_vals = [tuned.loc[m, metric] for m in models]
        ax.bar(x - width / 2, b_vals, width, label="Baseline", color="#94a3b8")
        ax.bar(x + width / 2, t_vals, width, label="Tuned", color="#2563eb")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(label)
        ax.set_title(f"Validation {label}: Baseline vs Tuned")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _format_markdown_table(df):
    cols = [
        "model",
        "variant",
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "train_time_sec",
        "best_params",
    ]
    headers = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [headers, sep]
    for _, row in df[cols].iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:.4f}" if c != "train_time_sec" else f"{val:.2f}s")
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_outputs(results_df, summary, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "classification_tuning_results.csv"
    md_path = output_dir / "classification_tuning_results.md"
    json_path = output_dir / "classification_tuning_summary.json"

    results_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    val_df = results_df[results_df["split"] == "validation"]
    test_df = results_df[results_df["split"] == "test"]
    sens = summary["leakage_sensitivity"]

    lines = [
        "# Task B — Classification Tuning & Evaluation",
        "",
        f"- **Feature set:** `{summary['feature_set']}` (zero post-booking leakage)",
        f"- **CV protocol:** {CV_SPLITS}-fold StratifiedKFold (`random_state={RANDOM_STATE}`)",
        f"- **Optimization metric:** `{SCORING}`",
        f"- **Selection criterion:** {summary['selection_criterion']}",
        f"- **Selected model:** **{summary['selected_model']}** (`{summary['selected_artifact']}`)",
        "",
        "## Validation Split (Baseline vs Tuned)",
        "",
        _format_markdown_table(val_df),
        "",
        "## Held-Out Test Split (One-Time Final Evaluation)",
        "",
        _format_markdown_table(test_df),
        "",
        "## Leakage Sensitivity Check (Logistic Regression: Base vs Extended)",
        "",
        "| feature_set | val_roc_auc | val_f1 | test_roc_auc | test_f1 |",
        "| --- | --- | --- | --- | --- |",
        (
            f"| Base (deployed protocol) | {sens['base']['val_roc_auc']:.4f} | "
            f"{sens['base']['val_f1']:.4f} | {sens['base']['test_roc_auc']:.4f} | "
            f"{sens['base']['test_f1']:.4f} |"
        ),
        (
            f"| Extended (+JUDGMENT_COLUMNS) | {sens['extended']['val_roc_auc']:.4f} | "
            f"{sens['extended']['val_f1']:.4f} | {sens['extended']['test_roc_auc']:.4f} | "
            f"{sens['extended']['test_f1']:.4f} |"
        ),
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path, json_path


def run_all(output_dir=OUTPUT_DIR, artifact_dir=ARTIFACT_DIR, skip_knn=False):
    train, val, test = prepare_splits("classification")
    X_train, y_train, _ = train
    X_val, y_val, _ = val
    X_test, y_test, _ = test

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    specs = model_specs(skip_knn=skip_knn)

    fitted = []
    rows = []
    search_spaces = {}

    for spec in specs:
        search_spaces[spec["name"]] = {
            "search": spec["search"],
            "param_grid": {
                k.removeprefix("model__"): v for k, v in spec["param_grid"].items()
            },
        }
        print(f"[classification] running baseline: {spec['name']}")
        base_pipe, base_meta = run_baseline(spec, X_train, y_train, cv)
        fitted.append((spec, "baseline", base_pipe, base_meta))

        print(f"[classification] tuning: {spec['name']}")
        tuned_pipe, tuned_meta = run_tuning(spec, X_train, y_train, cv)
        fitted.append((spec, "tuned", tuned_pipe, tuned_meta))

    artifact_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_tuned = None
    best_score = (-1.0, -1.0)

    for spec, variant, pipe, meta in fitted:
        val_metrics, _ = evaluate_split(pipe, X_val, y_val)
        rows.append(
            {
                "model": spec["name"],
                "variant": variant,
                "split": "validation",
                **meta,
                **val_metrics,
            }
        )
        if variant == "tuned":
            dump(pipe, artifact_dir / f"tuned_{spec['key']}.joblib")
            score = (val_metrics["roc_auc"], val_metrics["f1"])
            if score > best_score:
                best_score = score
                best_tuned = (spec, pipe, meta, val_metrics)

    best_spec, best_pipe, _, _ = best_tuned
    best_path = artifact_dir / "best_classification_model.joblib"
    dump(best_pipe, best_path)

    test_cms = {}
    for spec, variant, pipe, meta in fitted:
        test_metrics, cm = evaluate_split(pipe, X_test, y_test)
        rows.append(
            {
                "model": spec["name"],
                "variant": variant,
                "split": "test",
                **meta,
                **test_metrics,
            }
        )
        if variant == "tuned":
            test_cms[spec["name"]] = cm.tolist()
            save_confusion_matrix(
                cm,
                f"{spec['name']} (Tuned) — Test Confusion Matrix",
                output_dir / f"cm_{spec['key']}_tuned_test.png",
            )

    ext_pipe = build_model_pipeline(
        "classification",
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        include_judgment=tuple(JUDGMENT_COLUMNS["classification"]),
    )
    ext_pipe.fit(X_train, y_train)
    ext_val, _ = evaluate_split(ext_pipe, X_val, y_val)
    ext_test, _ = evaluate_split(ext_pipe, X_test, y_test)

    results_df = pd.DataFrame(rows)
    base_lr_val = results_df[
        (results_df["model"] == "Logistic Regression")
        & (results_df["variant"] == "baseline")
        & (results_df["split"] == "validation")
    ].iloc[0]
    base_lr_test = results_df[
        (results_df["model"] == "Logistic Regression")
        & (results_df["variant"] == "baseline")
        & (results_df["split"] == "test")
    ].iloc[0]

    summary = {
        "task": "classification",
        "target": "IsCanceled",
        "feature_set": "base",
        "cv_splits": CV_SPLITS,
        "random_state": RANDOM_STATE,
        "optimization_metric": SCORING,
        "selection_criterion": "Highest validation ROC-AUC (F1-score tie-breaker)",
        "selected_model": best_spec["name"],
        "selected_artifact": str(best_path.relative_to(ROOT)),
        "search_spaces": search_spaces,
        "test_confusion_matrices": test_cms,
        "leakage_sensitivity": {
            "base": {
                "val_roc_auc": float(base_lr_val["roc_auc"]),
                "val_f1": float(base_lr_val["f1"]),
                "test_roc_auc": float(base_lr_test["roc_auc"]),
                "test_f1": float(base_lr_test["f1"]),
            },
            "extended": {
                "val_roc_auc": ext_val["roc_auc"],
                "val_f1": ext_val["f1"],
                "test_roc_auc": ext_test["roc_auc"],
                "test_f1": ext_test["f1"],
            },
        },
    }

    write_outputs(results_df, summary, output_dir)
    save_comparison_plot(results_df, output_dir / "classification_baseline_vs_tuned.png")
    return results_df, summary


def main():
    parser = argparse.ArgumentParser(description="Tune Task B classification models.")
    parser.add_argument("--skip-knn", action="store_true", help="Skip KNN for fast run.")
    args = parser.parse_args()

    results_df, summary = run_all(skip_knn=args.skip_knn)
    print("\n" + "=" * 72)
    print(f"Selected Model: {summary['selected_model']}")
    print(f"Saved Artifact: {summary['selected_artifact']}")
    print("=" * 72)
    print(
        results_df[
            ["model", "variant", "split", "cv_roc_auc_mean", "f1", "roc_auc", "pr_auc"]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )


if __name__ == "__main__":
    main()
