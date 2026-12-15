"""
PCA is placed after the existing task-specific preprocessor and before
the estimator. Keeping PCA inside the sklearn Pipeline ensures that it
is fitted on training data only.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.preprocessing.pipeline import build_preprocessor


def build_pca_model_pipeline(
    task,
    estimator,
    n_components=0.95,
    include_judgment=(),
):
    """
    Parameters:
    task : str
        "regression" or "classification".
    estimator : sklearn estimator
        The model to train after PCA.
    n_components : float or int
        If float between 0 and 1, retain enough components to explain
        at least that proportion of variance.
        If int, retain exactly that many components.
    include_judgment : tuple
        Optional extra columns forwarded to the existing preprocessor.

    Returns
    sklearn.pipeline.Pipeline
        An unfitted pipeline. Call fit() using training data only.
    """
    return Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    task,
                    include_judgment=include_judgment,
                ),
            ),
            (
                "pca",
                PCA(
                    n_components=n_components,
                    svd_solver="full",
                ),
            ),
            ("model", estimator),
        ]
    )


def pca_variance_report(
    X_train,
    task,
    include_judgment=(),
):
    """Calculate explained variance using training data only.

    This function fits a fresh copy of the existing preprocessor on
    X_train, then fits PCA on that transformed training data.

    It returns one row per principal component.
    """
    preprocessor = build_preprocessor(
        task,
        include_judgment=include_judgment,
    )

    # Fit preprocessing on training data only.
    X_train_prepared = preprocessor.fit_transform(X_train)

    # Fit PCA on the prepared training data only.
    pca = PCA(svd_solver="full")
    pca.fit(X_train_prepared)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    return pd.DataFrame(
        {
            "component": np.arange(1, len(explained) + 1),
            "explained_variance_ratio": explained,
            "cumulative_explained_variance": cumulative,
        }
    )


def build_lda_model_pipeline(
    task,
    estimator,
    n_components=1,
    include_judgment=(),
):
    """
    Build a classification pipeline using LDA before the estimator.

    LDA is supervised, so it learns its components using both X and y
    during pipeline fitting.

    Parameters:
    task : str
        Must be "classification".
    estimator : sklearn estimator
        Classification model to train after LDA.
    n_components : int
        Number of LDA components. For binary classification,
        the maximum is 1.
    include_judgment : tuple
        Optional extra columns forwarded to the preprocessor.

    Returns
    sklearn.pipeline.Pipeline
        An unfitted pipeline.
    """
    if task != "classification":
        raise ValueError("LDA pipeline currently supports classification only.")

    if n_components != 1:
        raise ValueError("For binary classification, LDA supports only 1 component.")

    return Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    task,
                    include_judgment=include_judgment,
                ),
            ),
            (
                "lda",
                LinearDiscriminantAnalysis(
                    n_components=n_components,
                    solver="svd",
                ),
            ),
            ("model", estimator),
        ]
    )
