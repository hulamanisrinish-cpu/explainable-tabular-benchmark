"""Calibration and uncertainty utilities.

All functions accept probabilities with shape ``(n_samples, n_classes)`` or
``(n_samples,)`` for the positive class of a binary problem. Entropy is
reported in bits (base 2), so a binary prediction at 0.5 has entropy 1.0.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score

_EPS: float = 1e-12


def as_two_column_proba(proba: np.ndarray | Sequence[float]) -> np.ndarray:
    """Normalise probabilities to shape ``(n_samples, 2)``.

    Args:
        proba: Positive-class probabilities of shape ``(n,)`` or a full
            probability matrix of shape ``(n, 2)``.

    Returns:
        Array of shape ``(n, 2)`` with rows summing to one.
    """
    array = np.asarray(proba, dtype=float)
    if array.ndim == 1:
        p1 = np.clip(array, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])
    if array.ndim == 2 and array.shape[1] == 2:
        array = np.clip(array, 0.0, 1.0)
        return array / np.clip(array.sum(axis=1, keepdims=True), _EPS, None)
    raise ValueError(f"Expected shape (n,) or (n, 2), got {array.shape}.")


def prediction_entropy(proba: np.ndarray | Sequence[float]) -> np.ndarray:
    """Shannon entropy (in bits) of each predicted distribution.

    Args:
        proba: Probabilities, shape ``(n,)`` or ``(n, n_classes)``.

    Returns:
        Array of shape ``(n,)`` with one entropy value per row.
    """
    array = np.asarray(proba, dtype=float)
    if array.ndim == 1:
        array = as_two_column_proba(array)
    array = np.clip(array, _EPS, 1.0)
    return -np.sum(array * np.log2(array), axis=1)


def expected_calibration_error(
    y_true: np.ndarray,
    proba: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute the Expected Calibration Error (ECE) with equal-width bins.

    Confidence is the maximum predicted probability and accuracy is whether
    the arg-max prediction matches the label. ECE is the weighted average of
    ``|accuracy - confidence|`` over non-empty bins.

    Args:
        y_true: Integer labels, shape ``(n,)``.
        proba: Positive-class probabilities ``(n,)`` or matrix ``(n, n_classes)``.
        n_bins: Number of equal-width confidence bins.

    Returns:
        ECE in ``[0, 1]``. Lower is better.
    """
    y = np.asarray(y_true, dtype=int)
    proba_2d = as_two_column_proba(proba) if np.asarray(proba).ndim == 1 else np.asarray(proba, dtype=float)
    confidence = proba_2d.max(axis=1)
    predicted = proba_2d.argmax(axis=1)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lower) & (confidence <= upper)
        if lower == 0.0:  # include confidence exactly 0 in the first bin
            in_bin = (confidence >= lower) & (confidence <= upper)
        count = int(in_bin.sum())
        if count == 0:
            continue
        bin_accuracy = float((predicted[in_bin] == y[in_bin]).mean())
        bin_confidence = float(confidence[in_bin].mean())
        ece += (count / n) * abs(bin_accuracy - bin_confidence)
    return float(ece)


def reliability_curve(
    y_true: np.ndarray,
    proba: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute data for a reliability diagram.

    Returns:
        ``(mean_confidence, mean_accuracy, counts)`` per non-empty bin.
    """
    y = np.asarray(y_true, dtype=int)
    proba_2d = as_two_column_proba(proba) if np.asarray(proba).ndim == 1 else np.asarray(proba, dtype=float)
    confidence = proba_2d.max(axis=1)
    predicted = proba_2d.argmax(axis=1)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confidences: list[float] = []
    accuracies: list[float] = []
    counts: list[int] = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        in_bin = (confidence > lower) & (confidence <= upper)
        if index == 0:
            in_bin = (confidence >= lower) & (confidence <= upper)
        count = int(in_bin.sum())
        if count == 0:
            continue
        confidences.append(float(confidence[in_bin].mean()))
        accuracies.append(float((predicted[in_bin] == y[in_bin]).mean()))
        counts.append(count)
    return np.asarray(confidences), np.asarray(accuracies), np.asarray(counts)


def mean_entropy(proba: np.ndarray | Sequence[float]) -> float:
    """Mean predictive entropy in bits over all rows."""
    return float(prediction_entropy(proba).mean())


def mc_dropout_statistics(
    mc_probabilities: np.ndarray,
) -> dict[str, float]:
    """Summarise Monte Carlo dropout samples.

    Args:
        mc_probabilities: Samples of shape ``(n_samples, n_rows, 2)``, for
            example from ``MLPClassifier.mc_dropout_predict_proba``.

    Returns:
        Dictionary with the mean predicted probability, expected entropy under
        the posterior (mean of per-sample entropies), entropy of the mean
        prediction (total uncertainty), and their difference (mutual
        information, an epistemic uncertainty estimate). Entropies are in bits.
    """
    samples = np.asarray(mc_probabilities, dtype=float)
    if samples.ndim != 3 or samples.shape[2] != 2:
        raise ValueError(
            f"Expected shape (n_samples, n_rows, 2), got {samples.shape}."
        )
    mean_proba = samples.mean(axis=0)
    per_sample_entropy = np.stack(
        [prediction_entropy(sample) for sample in samples], axis=0
    ).mean(axis=0)
    total_entropy = prediction_entropy(mean_proba)
    epistemic = np.clip(total_entropy - per_sample_entropy, 0.0, None)
    return {
        "mean_predictive_entropy": float(total_entropy.mean()),
        "expected_entropy": float(per_sample_entropy.mean()),
        "mean_epistemic_mi": float(epistemic.mean()),
        "mean_confidence": float(mean_proba.max(axis=1).mean()),
        "mean_probability_std": float(samples[:, :, 1].std(axis=0).mean()),
    }


def ensemble_statistics(tree_probabilities: Iterable[np.ndarray]) -> dict[str, float]:
    """Summarise a bootstrap/RF ensemble's per-tree probabilities.

    Args:
        tree_probabilities: Iterable of arrays, one per tree, each of shape
            ``(n_rows, 2)``.

    Returns:
        Same keys as :func:`mc_dropout_statistics`.
    """
    samples = np.stack([np.asarray(p, dtype=float) for p in tree_probabilities], axis=0)
    return mc_dropout_statistics(samples)


def plot_reliability_diagram(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    ece_values: dict[str, float] | None = None,
    path: str | None = None,
):
    """Plot reliability diagrams for several models.

    Args:
        curves: Mapping from model name to ``(mean_confidence, mean_accuracy)``.
        ece_values: Optional mapping from model name to its ECE, shown in the
            legend.
        path: If given, save the figure to this path.

    Returns:
        The matplotlib figure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    markers = ["o", "s", "^", "D", "v"]
    for index, (name, (confidence, accuracy)) in enumerate(curves.items()):
        label = name
        if ece_values and name in ece_values:
            label = f"{name} (ECE = {ece_values[name]:.3f})"
        ax.plot(
            confidence,
            accuracy,
            marker=markers[index % len(markers)],
            linewidth=1.5,
            label=label,
        )
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram (test set)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def plot_entropy_histogram(
    entropies: dict[str, np.ndarray],
    *,
    path: str | None = None,
):
    """Plot per-row predictive entropy distributions for all models."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bins = np.linspace(0.0, 1.0, 21)
    for name, values in entropies.items():
        ax.hist(
            values,
            bins=bins,
            alpha=0.45,
            label=f"{name} (mean = {float(np.mean(values)):.3f} bits)",
            density=True,
        )
    ax.set_xlabel("Predictive entropy (bits)")
    ax.set_ylabel("Density")
    ax.set_title("Predictive uncertainty on the test set")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def accuracy_at_threshold(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> float:
    """Accuracy of the binary decision ``proba >= threshold``."""
    p1 = np.asarray(proba, dtype=float)
    if p1.ndim == 2:
        p1 = p1[:, 1]
    return float(accuracy_score(np.asarray(y_true, dtype=int), (p1 >= threshold).astype(int)))
