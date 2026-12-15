import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loader import DATA_PATH
from src.model_data import load_model, prepare_splits
from src.tuning.classification import (
    ARTIFACT_DIR,
    RANDOM_STATE,
    evaluate_split,
    model_specs,
    run_baseline,
    run_tuning,
)

pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="H2.csv not found")

REQUIRED_METRICS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "tn",
    "fp",
    "fn",
    "tp",
}


@pytest.fixture(scope="module")
def classification_subset():
    (X_train, y_train, _), (X_val, y_val, _), (X_test, y_test, _) = prepare_splits(
        "classification"
    )
    return (
        X_train.iloc[:400].copy(),
        y_train.iloc[:400].copy(),
        X_val.iloc[:200].copy(),
        y_val.iloc[:200].copy(),
        X_test.iloc[:10].copy(),
        y_test.iloc[:10].copy(),
    )


def test_model_specs_structure():
    specs = model_specs()
    assert [s["key"] for s in specs] == [
        "logistic_regression",
        "decision_tree",
        "knn",
    ]
    for spec in specs:
        assert spec["param_grid"]
        assert all(k.startswith("model__") for k in spec["param_grid"])

    no_knn = model_specs(skip_knn=True)
    assert [s["key"] for s in no_knn] == ["logistic_regression", "decision_tree"]


def test_baseline_and_evaluate_on_subset(classification_subset):
    X_train, y_train, X_val, y_val, _, _ = classification_subset
    dt_spec = next(s for s in model_specs() if s["key"] == "decision_tree")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    pipeline, meta = run_baseline(dt_spec, X_train, y_train, cv)
    metrics, cm = evaluate_split(pipeline, X_val, y_val)

    assert isinstance(pipeline, Pipeline)
    assert "preprocessor" in pipeline.named_steps
    assert 0.0 <= meta["cv_roc_auc_mean"] <= 1.0
    assert meta["train_time_sec"] >= 0.0
    assert meta["best_params"] == "default"
    assert REQUIRED_METRICS.issubset(metrics)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        assert 0.0 <= metrics[key] <= 1.0
    assert cm.shape == (2, 2)
    assert int(cm.sum()) == len(y_val)


def test_tuning_returns_fitted_pipeline(classification_subset):
    X_train, y_train, X_val, _, _, _ = classification_subset
    mini_spec = {
        "key": "decision_tree",
        "name": "Decision Tree",
        "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "search": "grid",
        "param_grid": {
            "model__max_depth": [4, 8],
            "model__min_samples_leaf": [2, 5],
        },
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    pipeline, meta = run_tuning(mini_spec, X_train, y_train, cv)
    parsed_params = json.loads(meta["best_params"])
    probs = pipeline.predict_proba(X_val)[:, 1]

    assert set(parsed_params) == {"max_depth", "min_samples_leaf"}
    assert 0.0 <= meta["cv_roc_auc_mean"] <= 1.0
    assert len(probs) == len(X_val)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_saved_best_artifact_single_row_inference(classification_subset):
    artifact_path = ARTIFACT_DIR / "best_classification_model.joblib"
    if not artifact_path.exists():
        pytest.skip("best_classification_model.joblib not generated locally")

    _, _, _, _, X_test, _ = classification_subset
    pipeline = load_model(artifact_path)
    single_row = X_test.iloc[[0]]

    pred = pipeline.predict(single_row)
    prob = pipeline.predict_proba(single_row)[:, 1]

    assert pred.shape == (1,)
    assert int(pred[0]) in (0, 1)
    assert prob.shape == (1,)
    assert 0.0 <= float(prob[0]) <= 1.0
