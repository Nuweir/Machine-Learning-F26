import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loader import DATA_PATH, load_and_split
from src.preprocessing.pipeline import filter_for_task, make_xy
from src.dimensionality_reduction import (
    build_pca_model_pipeline,
    pca_variance_report,
)
from src.dimensionality_reduction import (
    build_lda_model_pipeline,
)

pytestmark = pytest.mark.skipif(
    not DATA_PATH.exists(),
    reason="H2.csv not found",
)


@pytest.fixture(scope="module")
def splits():
    return load_and_split()


def _get_training_data(splits, task, sample_size=800):
    """Prepare a reproducible sample from the training split."""
    train = filter_for_task(splits[0], task)

    if len(train) > sample_size:
        train = train.sample(
            n=sample_size,
            random_state=42,
        )

    X, y = make_xy(train, task)

    return X, y


@pytest.mark.parametrize(
    "task,estimator",
    [
        ("regression", LinearRegression()),
        (
            "classification",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ],
)
def test_pca_pipeline_has_correct_structure(task, estimator):
    pipeline = build_pca_model_pipeline(
        task=task,
        estimator=estimator,
        n_components=0.95,
    )

    assert list(pipeline.named_steps.keys()) == [
        "preprocessor",
        "pca",
        "model",
    ]

    # The pipeline should be unfitted when created.
    assert not hasattr(
        pipeline.named_steps["pca"],
        "components_",
    )


@pytest.mark.parametrize(
    "task,estimator",
    [
        ("regression", LinearRegression()),
        (
            "classification",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ],
)
def test_pca_pipeline_fits_and_predicts(
    splits,
    task,
    estimator,
):
    X_train, y_train = _get_training_data(
        splits,
        task,
        sample_size=800,
    )

    val = filter_for_task(splits[1], task)

    if len(val) > 150:
        val = val.sample(
            n=150,
            random_state=42,
        )

    X_val, _ = make_xy(val, task)

    pipeline = build_pca_model_pipeline(
        task=task,
        estimator=estimator,
        n_components=0.95,
    )

    # Fit using training data only.
    pipeline.fit(X_train, y_train)

    # PCA should be fitted after pipeline.fit().
    pca = pipeline.named_steps["pca"]

    assert hasattr(pca, "components_")
    assert pca.n_components_ > 0

    # Validation data is transformed and predicted without refitting.
    predictions = pipeline.predict(X_val)

    assert len(predictions) == len(X_val)
    assert np.isfinite(predictions).all()


def test_pca_reduces_feature_dimensions(splits):
    X_train, y_train = _get_training_data(
        splits,
        "regression",
        sample_size=800,
    )

    pipeline = build_pca_model_pipeline(
        task="regression",
        estimator=LinearRegression(),
        n_components=0.95,
    )

    pipeline.fit(X_train, y_train)

    prepared = pipeline.named_steps["preprocessor"].transform(X_train)

    pca = pipeline.named_steps["pca"]

    assert pca.n_components_ <= prepared.shape[1]
    assert pca.n_components_ < prepared.shape[1]


@pytest.mark.parametrize(
    "task",
    ["regression", "classification"],
)
def test_pca_variance_report_is_valid(splits, task):
    X_train, _ = _get_training_data(
        splits,
        task,
        sample_size=500,
    )

    report = pca_variance_report(
        X_train,
        task,
    )

    assert not report.empty

    assert list(report.columns) == [
        "component",
        "explained_variance_ratio",
        "cumulative_explained_variance",
    ]

    assert report["component"].tolist() == list(range(1, len(report) + 1))

    explained = report["explained_variance_ratio"].to_numpy()
    cumulative = report["cumulative_explained_variance"].to_numpy()

    assert np.isfinite(explained).all()
    assert np.isfinite(cumulative).all()

    assert (explained >= 0).all()
    assert (cumulative >= 0).all()

    # Cumulative explained variance must never decrease.
    assert np.all(np.diff(cumulative) >= -1e-10)

    # All fitted components together should explain approximately
    # 100% of the variance.
    assert cumulative[-1] == pytest.approx(
        1.0,
        abs=1e-6,
    )


@pytest.mark.parametrize(
    "task",
    ["regression", "classification"],
)
def test_pca_variance_report_retains_at_least_95_percent(
    splits,
    task,
):
    X_train, _ = _get_training_data(
        splits,
        task,
        sample_size=500,
    )

    report = pca_variance_report(
        X_train,
        task,
    )

    components_for_95 = report[report["cumulative_explained_variance"] >= 0.95]

    assert not components_for_95.empty

    first_95 = components_for_95.iloc[0]

    assert first_95["cumulative_explained_variance"] >= 0.95


def test_lda_pipeline_has_correct_structure():
    estimator = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    pipeline = build_lda_model_pipeline(
        task="classification",
        estimator=estimator,
    )

    assert list(pipeline.named_steps.keys()) == [
        "preprocessor",
        "lda",
        "model",
    ]

    # LDA should not be fitted when the pipeline is created.
    assert not hasattr(
        pipeline.named_steps["lda"],
        "scalings_",
    )


def test_lda_pipeline_fits_and_predicts(splits):
    X_train, y_train = _get_training_data(
        splits,
        "classification",
        sample_size=800,
    )

    val = filter_for_task(splits[1], "classification")

    if len(val) > 150:
        val = val.sample(
            n=150,
            random_state=42,
        )

    X_val, _ = make_xy(val, "classification")

    pipeline = build_lda_model_pipeline(
        task="classification",
        estimator=LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    assert len(predictions) == len(X_val)
    assert np.isfinite(predictions).all()

    # LDA should be fitted after pipeline.fit().
    lda = pipeline.named_steps["lda"]

    assert hasattr(lda, "scalings_")
    assert lda.n_components == 1


def test_lda_produces_one_component(splits):
    X_train, y_train = _get_training_data(
        splits,
        "classification",
        sample_size=800,
    )

    pipeline = build_lda_model_pipeline(
        task="classification",
        estimator=LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    )

    pipeline.fit(X_train, y_train)

    prepared = pipeline.named_steps["preprocessor"].transform(X_train)

    transformed = pipeline.named_steps["lda"].transform(prepared)

    assert transformed.ndim == 2
    assert transformed.shape[1] == 1


@pytest.mark.parametrize(
    "task",
    ["regression", "clustering", "invalid"],
)
def test_lda_rejects_unsupported_tasks(task):
    with pytest.raises(ValueError):
        build_lda_model_pipeline(
            task=task,
            estimator=LogisticRegression(),
        )


@pytest.mark.parametrize(
    "n_components",
    [0, 2, -1],
)
def test_lda_rejects_invalid_component_count(n_components):
    with pytest.raises(ValueError):
        build_lda_model_pipeline(
            task="classification",
            estimator=LogisticRegression(),
            n_components=n_components,
        )
