"""Unit tests for models, metric computation and uncertainty helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.data import RANDOM_STATE
from src.evaluate import compute_metrics, measure_latency_ms
from src.explain import aggregate_to_base_features, base_feature_name, top_k_features
from src.models import (
    MLPClassifier,
    build_random_forest,
    set_global_seed,
)
from src.uncertainty import (
    as_two_column_proba,
    expected_calibration_error,
    mc_dropout_statistics,
    mean_entropy,
    prediction_entropy,
    reliability_curve,
)


@pytest.fixture(scope="module")
def synthetic_data():
    X, y = make_classification(
        n_samples=240,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        weights=[0.6, 0.4],
        random_state=RANDOM_STATE,
    )
    return X.astype(np.float32), y.astype(int)


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------


def test_random_forest_probabilities(synthetic_data):
    X, y = synthetic_data
    forest = build_random_forest(seed=RANDOM_STATE, n_estimators=50).fit(X, y)
    proba = forest.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert ((proba >= 0.0) & (proba <= 1.0)).all()


def test_random_forest_is_reproducible(synthetic_data):
    X, y = synthetic_data
    first = build_random_forest(seed=7, n_estimators=30).fit(X, y).predict_proba(X)
    second = build_random_forest(seed=7, n_estimators=30).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(first, second)


# ---------------------------------------------------------------------------
# PyTorch MLP
# ---------------------------------------------------------------------------


def test_mlp_fit_logs_history_and_early_stopping(synthetic_data):
    X, y = synthetic_data
    set_global_seed(RANDOM_STATE)
    mlp = MLPClassifier(
        input_dim=X.shape[1],
        hidden_dims=(16,),
        max_epochs=40,
        patience=5,
        seed=RANDOM_STATE,
    ).fit(X, y)

    assert len(mlp.history_) == mlp.epochs_trained_
    assert 1 <= mlp.epochs_trained_ <= 40
    for entry in mlp.history_:
        assert set(entry) == {
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
        }
        assert np.isfinite(entry["train_loss"]) and entry["train_loss"] >= 0.0
        assert 0.0 <= entry["train_accuracy"] <= 1.0
        assert 0.0 <= entry["val_accuracy"] <= 1.0

    # The restored checkpoint is the best validation epoch.
    best_val_loss = min(entry["val_loss"] for entry in mlp.history_)
    assert mlp.best_val_loss_ == pytest.approx(best_val_loss)
    assert mlp.best_epoch_ == min(
        entry["epoch"] for entry in mlp.history_ if entry["val_loss"] == best_val_loss
    )
    if mlp.stopped_early_:
        assert mlp.epochs_trained_ < 40


def test_mlp_predict_proba_and_predict(synthetic_data):
    X, y = synthetic_data
    mlp = MLPClassifier(input_dim=X.shape[1], hidden_dims=(16,), max_epochs=15, seed=1)
    with pytest.raises(RuntimeError):
        mlp.predict_proba(X)

    mlp.fit(X, y)
    proba = mlp.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert ((proba >= 0.0) & (proba <= 1.0)).all()

    labels = mlp.predict(X)
    assert labels.shape == (len(X),)
    assert set(np.unique(labels)).issubset({0, 1})
    np.testing.assert_array_equal(labels, (proba[:, 1] >= 0.5).astype(int))


def test_mlp_is_reproducible(synthetic_data):
    X, y = synthetic_data
    first = MLPClassifier(input_dim=X.shape[1], hidden_dims=(8,), max_epochs=10, seed=5).fit(X, y)
    second = MLPClassifier(input_dim=X.shape[1], hidden_dims=(8,), max_epochs=10, seed=5).fit(X, y)
    np.testing.assert_allclose(first.predict_proba(X), second.predict_proba(X))
    assert first.epochs_trained_ == second.epochs_trained_


def test_mlp_mc_dropout(synthetic_data):
    X, y = synthetic_data
    mlp = MLPClassifier(input_dim=X.shape[1], hidden_dims=(16,), max_epochs=15, seed=3).fit(X, y)
    samples = mlp.mc_dropout_predict_proba(X[:20], n_samples=25, seed=11)
    assert samples.shape == (25, 20, 2)
    assert np.allclose(samples.sum(axis=2), 1.0)

    # Different dropout masks must give different probabilities.
    assert not np.allclose(samples[0], samples[1])

    # Deterministic for a fixed seed.
    repeated = mlp.mc_dropout_predict_proba(X[:20], n_samples=25, seed=11)
    np.testing.assert_allclose(samples, repeated)

    # Dropout is disabled again after the call.
    assert not mlp.net.training

    stats = mc_dropout_statistics(samples)
    assert 0.0 <= stats["mean_predictive_entropy"] <= 1.0
    assert stats["mean_epistemic_mi"] >= 0.0
    assert 0.0 < stats["mean_confidence"] <= 1.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_compute_metrics_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.99, 0.01], [0.98, 0.02], [0.02, 0.98], [0.01, 0.99]])
    metrics = compute_metrics(y, proba)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["log_loss"] < 0.03
    assert metrics["ece"] < 0.03
    assert metrics["mean_entropy"] < 0.2


def test_compute_metrics_known_values():
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    y = np.array([0, 1, 0, 1])
    p1 = np.array([0.9, 0.4, 0.6, 0.8])
    metrics = compute_metrics(y, p1, n_bins=5)
    predicted = (p1 >= 0.5).astype(int)
    # Only row 3 is correct -> accuracy 0.25.
    assert predicted.tolist() == [1, 0, 1, 1]
    # TP = 1 (row 3), FP = 2 (rows 0, 2), FN = 1 (row 1) -> F1 = 0.4.
    assert metrics["accuracy"] == pytest.approx(0.25)
    assert metrics["f1"] == pytest.approx(0.4)
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(y, p1))
    assert metrics["brier"] == pytest.approx(brier_score_loss(y, p1))
    assert metrics["log_loss"] == pytest.approx(
        log_loss(y, np.column_stack([1 - p1, p1]), labels=[0, 1])
    )
    assert 0.0 <= metrics["ece"] <= 1.0
    assert 0.0 < metrics["mean_entropy"] < 1.0


def test_compute_metrics_accepts_one_dimensional_probability():
    y = np.array([0, 1, 0, 1])
    p1 = np.array([0.1, 0.9, 0.2, 0.8])
    from_matrix = compute_metrics(y, np.column_stack([1 - p1, p1]))
    from_vector = compute_metrics(y, p1)
    assert from_matrix == pytest.approx(from_vector)


def test_compute_metrics_constant_predictions_do_not_crash():
    y = np.array([0, 0, 1, 1])
    metrics = compute_metrics(y, np.full(4, 0.5))
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2 / 3)


def test_ece_perfect_calibration_is_zero():
    # Each confidence bin has exactly the accuracy it claims.
    y = np.array([1] * 10 + [0] * 10)
    proba = np.array([1.0] * 10 + [0.0] * 10)
    assert expected_calibration_error(y, proba, n_bins=10) == pytest.approx(0.0)


def test_ece_detects_overconfidence():
    y = np.array([0, 1, 0, 1])
    # Every prediction is wrong with 0.99 confidence, so the gap is 0.99 - 0.
    proba = np.array([[0.01, 0.99], [0.99, 0.01], [0.01, 0.99], [0.99, 0.01]])
    ece = expected_calibration_error(y, proba, n_bins=10)
    assert ece == pytest.approx(0.99, abs=1e-9)


def test_reliability_curve_counts_sum_to_n():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    proba = np.array([0.1, 0.8, 0.3, 0.6, 0.9, 0.2, 0.7, 0.4])
    confidence, accuracy, counts = reliability_curve(y, proba, n_bins=5)
    assert int(counts.sum()) == len(y)
    assert len(confidence) == len(accuracy) == len(counts)
    assert ((accuracy >= 0.0) & (accuracy <= 1.0)).all()


def test_as_two_column_proba():
    np.testing.assert_allclose(
        as_two_column_proba([0.2, 0.7]), [[0.8, 0.2], [0.3, 0.7]]
    )
    with pytest.raises(ValueError):
        as_two_column_proba(np.zeros((4, 3)))


def test_entropy_values():
    assert prediction_entropy(np.array([0.5]))[0] == pytest.approx(1.0)
    assert prediction_entropy(np.array([1.0, 0.0]))[0] == pytest.approx(0.0, abs=1e-9)
    p = np.array([[0.9, 0.1], [0.6, 0.4]])
    expected = -(0.9 * np.log2(0.9) + 0.1 * np.log2(0.1))
    assert mean_entropy(p) == pytest.approx(
        (expected - (0.6 * np.log2(0.6) + 0.4 * np.log2(0.4))) / 2
    )


def test_measure_latency_returns_positive_median():
    calls = {"count": 0}

    def fn():
        calls["count"] += 1
        return 1

    latency = measure_latency_ms(fn, warmup=2, repeats=5)
    assert latency >= 0.0
    assert calls["count"] == 7


def test_explain_helpers():
    shap_frame = pd.DataFrame(
        {
            "age": [0.2, -0.4],
            "cp=1.0": [0.1, 0.1],
            "cp=2.0": [0.5, -0.3],
            "sex=1.0": [0.05, 0.05],
        }
    )
    top = top_k_features(shap_frame, k=2)
    assert top["feature"].tolist() == ["cp=2.0", "age"]
    assert top["rank"].tolist() == [1, 2]

    grouped = aggregate_to_base_features(shap_frame)
    assert grouped.index[0] == "cp"
    assert grouped["cp"] == pytest.approx(0.3 + 0.2)  # mean |0.1| + mean |0.1, -0.3|
    assert base_feature_name("thal=7.0") == "thal"
    assert base_feature_name("age") == "age"
