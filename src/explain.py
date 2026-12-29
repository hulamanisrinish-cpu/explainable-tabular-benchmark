"""SHAP-based explainability for the Random Forest and MLP models.

SHAP values are computed on the preprocessed (encoded) feature space. Global
importance is the mean absolute SHAP value per encoded feature. For readable
comparison across models, one-hot columns are also aggregated back to their
original feature (for example ``cp=2.0`` -> ``cp``) by summing the mean
absolute SHAP values of that feature's dummy columns.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

#: Fixed seed for permutation-based SHAP.
RANDOM_STATE: int = 42


def _positive_class_values(values: Any) -> np.ndarray:
    """Normalise SHAP output to ``(n_samples, n_features)`` for class 1.

    Different SHAP versions return a list ``[class0, class1]``, a 3-D array
    ``(n_samples, n_features, n_classes)`` or a 2-D array for binary models.
    """
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    array = np.asarray(values)
    if array.ndim == 3:
        # (n_samples, n_features, n_classes) -> positive class
        array = array[:, :, 1] if array.shape[2] > 1 else array[:, :, 0]
    if array.ndim != 2:
        raise ValueError(f"Unexpected SHAP value shape: {array.shape}")
    return array


def compute_shap_tree(
    model: Any,
    X: pd.DataFrame,
    *,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Exact TreeSHAP values for a fitted tree ensemble.

    Args:
        model: Fitted scikit-learn random forest classifier.
        X: Preprocessed features as a DataFrame (used for feature names).
        seed: Unused for exact TreeSHAP; kept for a uniform interface.

    Returns:
        DataFrame of SHAP values for class 1 with the shape of ``X``. The
        output scale is whatever SHAP's ``TreeExplainer`` uses for this
        estimator (tree-path values), so do not compare magnitudes directly
        with probability-scale values from :func:`compute_shap_permutation`.
    """
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    array = _positive_class_values(values)
    return pd.DataFrame(array, columns=X.columns, index=X.index)


def compute_shap_permutation(
    predict_proba: Callable[[np.ndarray], np.ndarray],
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
    *,
    seed: int = RANDOM_STATE,
    n_background: int = 50,
    max_evals: int | None = None,
) -> pd.DataFrame:
    """Model-agnostic SHAP values with the permutation explainer.

    The explained function is the positive-class probability. Values are on
    the probability scale.

    Args:
        predict_proba: Callable that maps a 2-D array to ``(n, 2)`` probabilities.
        X_background: Reference data used to build the independent masker.
        X_explain: Rows to explain.
        seed: Seed for the background subsample and the permutation order.
        n_background: Maximum number of background rows.
        max_evals: Optional evaluation budget for the permutation explainer.

    Returns:
        DataFrame of SHAP values with the shape of ``X_explain``.
    """
    import shap

    rng = np.random.default_rng(seed)
    background = np.asarray(X_background, dtype=float)
    if len(background) > n_background:
        indices = rng.choice(len(background), size=n_background, replace=False)
        background = background[np.sort(indices)]
    X = np.asarray(X_explain, dtype=float)

    def positive_probability(data: np.ndarray) -> np.ndarray:
        proba = np.asarray(predict_proba(data), dtype=float)
        if proba.ndim == 1:
            return proba
        return proba[:, 1]

    masker = shap.maskers.Independent(background, max_samples=len(background))
    try:
        explainer = shap.PermutationExplainer(positive_probability, masker, seed=seed)
    except TypeError:  # older SHAP without the seed argument
        explainer = shap.PermutationExplainer(positive_probability, masker)
    kwargs = {"max_evals": max_evals} if max_evals is not None else {}
    values = _positive_class_values(explainer(X, **kwargs).values)
    return pd.DataFrame(values, columns=X_explain.columns, index=X_explain.index)


def top_k_features(
    shap_values: pd.DataFrame, *, k: int = 5
) -> pd.DataFrame:
    """Rank encoded features by mean absolute SHAP value.

    Returns:
        DataFrame with columns ``rank``, ``feature``, ``mean_abs_shap``.
    """
    importance = shap_values.abs().mean(axis=0).sort_values(ascending=False)
    top = importance.head(k)
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(top) + 1),
            "feature": top.index.astype(str),
            "mean_abs_shap": top.to_numpy(dtype=float),
        }
    )


def base_feature_name(feature: str) -> str:
    """Map an encoded feature name back to its raw feature name.

    ``"cp=2.0"`` becomes ``"cp"``; numeric names such as ``"age"`` are
    returned unchanged.
    """
    return feature.split("=", 1)[0]


def aggregate_to_base_features(shap_values: pd.DataFrame) -> pd.Series:
    """Sum mean absolute SHAP values over the encoded columns of each raw feature.

    Returns:
        Series indexed by raw feature name, sorted descending.
    """
    mean_abs = shap_values.abs().mean(axis=0)
    grouped = mean_abs.groupby(lambda column: base_feature_name(str(column))).sum()
    return grouped.sort_values(ascending=False)


def global_importance_table(
    shap_by_model: dict[str, pd.DataFrame], *, top_k: int = 5
) -> pd.DataFrame:
    """Build a long table of top-k raw features per model for the README."""
    frames: list[pd.DataFrame] = []
    for model_name, values in shap_by_model.items():
        grouped = aggregate_to_base_features(values).head(top_k)
        frames.append(
            pd.DataFrame(
                {
                    "model": model_name,
                    "rank": np.arange(1, len(grouped) + 1),
                    "feature": grouped.index.astype(str),
                    "mean_abs_shap": grouped.to_numpy(dtype=float),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["model", "rank", "feature", "mean_abs_shap"])
    return pd.concat(frames, ignore_index=True)


def plot_global_importance(
    shap_by_model: dict[str, pd.DataFrame],
    *,
    top_k: int = 10,
    path: str | None = None,
):
    """Horizontal bar chart of top-k raw features per model.

    Args:
        shap_by_model: Mapping from model name to SHAP values DataFrame.
        top_k: Number of raw features per model.
        path: If given, save the figure to this path.

    Returns:
        The matplotlib figure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_names = list(shap_by_model)
    fig, axes = plt.subplots(
        1, len(model_names), figsize=(6.0 * max(len(model_names), 1), 4.6), squeeze=False
    )
    for axis, model_name in zip(axes[0], model_names):
        grouped = aggregate_to_base_features(shap_by_model[model_name]).head(top_k)[::-1]
        axis.barh(grouped.index.astype(str), grouped.to_numpy(dtype=float), color="#4C72B0")
        axis.set_xlabel("Mean |SHAP value|")
        axis.set_title(f"{model_name}: top {top_k} features")
        axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def plot_shap_beeswarm(
    shap_values: pd.DataFrame,
    features: pd.DataFrame,
    *,
    title: str,
    max_display: int = 10,
    path: str | None = None,
):
    """Save a SHAP beeswarm summary plot for one model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    shap.summary_plot(
        shap_values.to_numpy(dtype=float),
        features.to_numpy(dtype=float),
        feature_names=[str(c) for c in features.columns],
        max_display=max_display,
        show=False,
        plot_size=(7.0, 5.0),
    )
    figure = plt.gcf()
    figure.suptitle(title, y=1.0)
    figure.tight_layout()
    if path is not None:
        figure.savefig(path, dpi=150, bbox_inches="tight")
    return figure
