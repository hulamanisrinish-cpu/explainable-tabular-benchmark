"""Run the full benchmark: train models, evaluate, explain and save results.

Usage::

    python -m src.evaluate

Steps:
1. Load the UCI Heart Disease (Cleveland) data and make a stratified split.
2. Fit the preprocessing pipeline on the training set only.
3. Train the Random Forest baseline and the PyTorch MLP (early stopping).
4. Fit the TabTune model (OrionMSP) in inference mode and in fine-tuning
   mode. ``TabPFN`` is used as a fallback candidate. A failure in TabTune is
   logged and recorded in ``results/run_status.json``; the run continues.
5. Compute accuracy, F1, ROC-AUC, log loss, Brier score, ECE, predictive
   entropy and median inference latency for every model.
6. Estimate uncertainty (Random Forest tree ensemble, MLP Monte Carlo dropout).
7. Compute SHAP values for the Random Forest and the MLP.
8. Write CSV files, plots and a status report under ``results/``.

The TabTune model is OrionMSP (inference and fine-tuned). TabPFN is kept as
an automatic fallback candidate; see :func:`src.models.build_tabtune_classifier`.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)

from . import explain as explain_mod
from .data import (
    RANDOM_STATE,
    SOURCE_CITATION,
    SOURCE_URL,
    TEST_SIZE,
    PROJECT_ROOT,
    dataset_summary,
    fit_preprocessor,
    load_heart_disease,
    split_data,
)
from .models import (
    TABTUNE_CANDIDATES,
    MLPClassifier,
    build_random_forest,
    build_tabtune_classifier,
    set_global_seed,
)
from .uncertainty import (
    as_two_column_proba,
    ensemble_statistics,
    expected_calibration_error,
    mc_dropout_statistics,
    mean_entropy,
    plot_entropy_histogram,
    plot_reliability_diagram,
    prediction_entropy,
    reliability_curve,
)

LOGGER = logging.getLogger(__name__)

RESULTS_DIR: Path = PROJECT_ROOT / "results"
PLOTS_DIR: Path = RESULTS_DIR / "plots"

#: Number of Monte Carlo dropout passes for the MLP.
MC_DROPOUT_SAMPLES: int = 100
#: Fine-tuning settings passed to TabTune (meta-learning episodes).
#: TabTune's defaults (5 epochs x 1000 episodes) take about an hour per epoch
#: for OrionMSP on a laptop CPU, so the benchmark uses a small fixed budget.
TABTUNE_FINETUNE_EPOCHS: int = 1
TABTUNE_FINETUNE_LR: float = 2e-6
TABTUNE_FINETUNE_SUPPORT: int = 48
TABTUNE_FINETUNE_QUERY: int = 32
TABTUNE_FINETUNE_EPISODES: int = 16
#: Latency measurement settings.
LATENCY_WARMUP: int = 3
LATENCY_REPEATS: int = 30
#: TabTune inference is much slower per call, so it gets fewer repeats.
LATENCY_WARMUP_TABTUNE: int = 1
LATENCY_REPEATS_TABTUNE: int = 5
LATENCY_REPEATS_TABTUNE_FINETUNE: int = 3
#: Number of bins for ECE and the reliability diagram.
N_BINS: int = 10


# ---------------------------------------------------------------------------
# Metrics and timing
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    proba: np.ndarray,
    *,
    threshold: float = 0.5,
    n_bins: int = N_BINS,
) -> dict[str, float]:
    """Compute the classification metrics for one model.

    Args:
        y_true: Binary labels, shape ``(n,)``.
        proba: Positive-class probabilities ``(n,)`` or a full matrix
            ``(n, 2)``.
        threshold: Decision threshold for accuracy and F1.
        n_bins: Number of bins for ECE.

    Returns:
        Dictionary with accuracy, f1, roc_auc, log_loss, brier, ece and
        mean_entropy (bits).
    """
    y = np.asarray(y_true, dtype=int)
    proba_2d = as_two_column_proba(proba)
    p1 = proba_2d[:, 1]
    predicted = (p1 >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p1)),
        "log_loss": float(log_loss(y, proba_2d, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p1)),
        "ece": float(expected_calibration_error(y, proba_2d, n_bins=n_bins)),
        "mean_entropy": float(mean_entropy(proba_2d)),
    }


def measure_latency_ms(
    predict_fn: Callable[[], Any],
    *,
    warmup: int = LATENCY_WARMUP,
    repeats: int = LATENCY_REPEATS,
) -> float:
    """Measure the median wall-clock time of one prediction call.

    Args:
        predict_fn: Zero-argument callable that performs one full prediction
            on the test set.
        warmup: Number of unmeasured calls to warm caches and threads.
        repeats: Number of measured calls.

    Returns:
        Median latency in milliseconds.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    for _ in range(max(0, warmup)):
        predict_fn()
    timings: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict_fn()
        timings.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(timings))


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _environment_info() -> dict[str, str]:
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "torch",
        "matplotlib",
        "shap",
        "tabtune",
    ]
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        **{package: _package_version(package) for package in packages},
    }
    spec = importlib.util.find_spec("dlbacktrace")
    info["dlbacktrace"] = "available" if spec is not None else "not installed"
    return info


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_roc_curves(
    y_true: np.ndarray,
    probabilities: dict[str, np.ndarray],
    *,
    path: Path,
) -> None:
    """Save ROC curves for all evaluated models."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for name, p1 in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, p1)
        auc = roc_auc_score(y_true, p1)
        ax.plot(fpr, tpr, linewidth=1.5, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mlp_history(history: pd.DataFrame, *, path: Path) -> None:
    """Save MLP loss and accuracy curves per epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].set_title("MLP loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_accuracy"], label="train")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("MLP accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def run_benchmark(
    *,
    results_dir: Path = RESULTS_DIR,
    plots_dir: Path = PLOTS_DIR,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run the whole benchmark and write results to disk.

    Args:
        results_dir: Directory for CSV and JSON result files.
        plots_dir: Directory for PNG plots.
        seed: Global random seed.

    Returns:
        The metrics table (one row per model).
    """
    set_global_seed(seed)
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )

    X, y = load_heart_disease()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=TEST_SIZE, seed=seed)
    preprocessor, X_train_t, X_test_t = fit_preprocessor(X_train, X_test)
    n_test = int(len(X_test))
    y_test_array = y_test.to_numpy(dtype=int)

    status: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "test_size": TEST_SIZE,
        "dataset": {
            "name": "UCI Heart Disease (Cleveland)",
            "source_url": SOURCE_URL,
            "citation": SOURCE_CITATION,
            "n_rows": int(len(X)),
            "n_features_raw": int(X.shape[1]),
            "n_features_encoded": int(X_train_t.shape[1]),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "summary": dataset_summary(X, y),
        },
        "environment": _environment_info(),
        "tabtune_attempts": [],
        "explainability": {},
        "dlbacktrace": {
            "available": importlib.util.find_spec("dlbacktrace") is not None,
            "note": (
                "DLBacktrace was not installed; no relevance scores were computed. "
                "Documented as future work."
            ),
        },
    }

    rows: list[dict[str, Any]] = []
    probabilities: dict[str, np.ndarray] = {}
    entropy_by_model: dict[str, np.ndarray] = {}
    reliability: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ece_by_model: dict[str, float] = {}
    uncertainty_rows: list[dict[str, Any]] = []

    def record(
        name: str,
        family: str,
        proba_2d: np.ndarray,
        *,
        fit_time_s: float,
        latency_ms: float,
        notes: str = "",
    ) -> None:
        """Evaluate one model and append its results to the shared containers."""
        proba_2d = as_two_column_proba(proba_2d)
        metrics = compute_metrics(y_test_array, proba_2d, n_bins=N_BINS)
        confidence, accuracy, _ = reliability_curve(y_test_array, proba_2d, n_bins=N_BINS)
        reliability[name] = (confidence, accuracy)
        ece_by_model[name] = metrics["ece"]
        probabilities[name] = proba_2d[:, 1]
        entropy_by_model[name] = prediction_entropy(proba_2d)
        rows.append(
            {
                "model": name,
                "family": family,
                **metrics,
                "latency_ms_per_call": latency_ms,
                "latency_ms_per_sample": latency_ms / max(n_test, 1),
                "fit_time_s": fit_time_s,
                "notes": notes,
            }
        )
        LOGGER.info(
            "%s | acc=%.4f f1=%.4f auc=%.4f logloss=%.4f ece=%.4f latency=%.3f ms",
            name,
            metrics["accuracy"],
            metrics["f1"],
            metrics["roc_auc"],
            metrics["log_loss"],
            metrics["ece"],
            latency_ms,
        )

    # ------------------------------------------------------------------
    # 1. Random Forest baseline
    # ------------------------------------------------------------------
    LOGGER.info("Training Random Forest ...")
    started = time.perf_counter()
    forest = build_random_forest(seed=seed)
    forest.fit(X_train_t, y_train)
    forest_fit_time = time.perf_counter() - started
    forest_proba = forest.predict_proba(X_test_t)
    forest_latency = measure_latency_ms(lambda: forest.predict_proba(X_test_t))
    record(
        "Random Forest",
        "classical",
        forest_proba,
        fit_time_s=forest_fit_time,
        latency_ms=forest_latency,
        notes=f"n_estimators={forest.n_estimators}",
    )

    tree_probabilities = np.stack(
        [tree.predict_proba(np.asarray(X_test_t))[:, 1] for tree in forest.estimators_],
        axis=0,
    )
    tree_samples = np.stack([1.0 - tree_probabilities, tree_probabilities], axis=-1)
    forest_uncertainty = ensemble_statistics(tree_samples)
    uncertainty_rows.append(
        {"model": "Random Forest", "method": f"tree ensemble ({forest.n_estimators} trees)", **forest_uncertainty}
    )

    # ------------------------------------------------------------------
    # 2. PyTorch MLP with early stopping
    # ------------------------------------------------------------------
    LOGGER.info("Training PyTorch MLP ...")
    started = time.perf_counter()
    mlp = MLPClassifier(input_dim=X_train_t.shape[1], seed=seed)
    mlp.fit(X_train_t, y_train)
    mlp_fit_time = time.perf_counter() - started
    mlp_proba = mlp.predict_proba(X_test_t)
    mlp_latency = measure_latency_ms(lambda: mlp.predict_proba(X_test_t))
    record(
        "PyTorch MLP",
        "deep learning",
        mlp_proba,
        fit_time_s=mlp_fit_time,
        latency_ms=mlp_latency,
        notes=(
            f"early stopping at epoch {mlp.epochs_trained_}; best epoch "
            f"{mlp.best_epoch_}; stopped_early={mlp.stopped_early_}"
        ),
    )
    mlp_history = pd.DataFrame(mlp.history_)
    mlp_history.to_csv(results_dir / "mlp_history.csv", index=False)
    plot_mlp_history(mlp_history, path=plots_dir / "mlp_training_curves.png")

    mc_samples = mlp.mc_dropout_predict_proba(X_test_t, n_samples=MC_DROPOUT_SAMPLES, seed=seed)
    mlp_uncertainty = mc_dropout_statistics(mc_samples)
    uncertainty_rows.append(
        {
            "model": "PyTorch MLP",
            "method": f"Monte Carlo dropout ({MC_DROPOUT_SAMPLES} passes)",
            **mlp_uncertainty,
        }
    )

    # ------------------------------------------------------------------
    # 3. TabTune: inference (zero-shot) and fine-tuned where supported
    # ------------------------------------------------------------------
    tabtune_specs = [
        ("inference", "zero-shot"),
        ("finetune", "fine-tuned"),
    ]
    for strategy, mode_label in tabtune_specs:
        fitted_label: str | None = None
        for candidate in TABTUNE_CANDIDATES:
            attempt_key = f"{candidate}:{strategy}"
            try:
                LOGGER.info("Fitting TabTune %s (%s) ...", candidate, strategy)
                started = time.perf_counter()
                tabtune_model = build_tabtune_classifier(
                    candidate,
                    strategy,
                    seed=seed,
                    epochs=TABTUNE_FINETUNE_EPOCHS,
                    learning_rate=TABTUNE_FINETUNE_LR,
                    support_size=TABTUNE_FINETUNE_SUPPORT,
                    query_size=TABTUNE_FINETUNE_QUERY,
                    n_episodes=TABTUNE_FINETUNE_EPISODES,
                )
                tabtune_model.fit(X_train, y_train)
                tabtune_fit_time = time.perf_counter() - started
                tabtune_proba = tabtune_model.predict_proba(X_test)
                repeats = (
                    LATENCY_REPEATS_TABTUNE
                    if strategy == "inference"
                    else LATENCY_REPEATS_TABTUNE_FINETUNE
                )
                tabtune_latency = measure_latency_ms(
                    lambda model=tabtune_model: model.predict_proba(X_test),
                    warmup=LATENCY_WARMUP_TABTUNE,
                    repeats=repeats,
                )
                label = f"TabTune {candidate} ({mode_label})"
                record(
                    label,
                    "tabular foundation model",
                    tabtune_proba,
                    fit_time_s=tabtune_fit_time,
                    latency_ms=tabtune_latency,
                    notes=f"tabtune {tabtune_model.backend_version}; model={candidate}; strategy={strategy}",
                )
                uncertainty_rows.append(
                    {
                        "model": label,
                        "method": "single probabilistic prediction (TabTune)",
                        "mean_predictive_entropy": mean_entropy(tabtune_proba),
                        "expected_entropy": np.nan,
                        "mean_epistemic_mi": np.nan,
                        "mean_confidence": float(np.max(tabtune_proba, axis=1).mean()),
                        "mean_probability_std": np.nan,
                    }
                )
                status["tabtune_attempts"].append(
                    {"key": attempt_key, "status": "ok", "fit_time_s": tabtune_fit_time}
                )
                fitted_label = label
                break
            except Exception as exc:  # noqa: BLE001 - failures are reported, not hidden
                message = f"{type(exc).__name__}: {exc}"
                LOGGER.warning("TabTune attempt %s failed: %s", attempt_key, message)
                status["tabtune_attempts"].append(
                    {"key": attempt_key, "status": "failed", "error": message}
                )
        if fitted_label is None:
            LOGGER.warning("No TabTune candidate succeeded for strategy=%s.", strategy)

    # ------------------------------------------------------------------
    # 4. Save metric tables and plots
    # ------------------------------------------------------------------
    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(results_dir / "metrics.csv", index=False)

    uncertainty_frame = pd.DataFrame(uncertainty_rows)
    uncertainty_frame.to_csv(results_dir / "uncertainty.csv", index=False)

    plot_reliability_diagram(
        reliability,
        ece_values=ece_by_model,
        path=str(plots_dir / "reliability_diagram.png"),
    )
    plt.close("all")
    plot_roc_curves(y_test_array, probabilities, path=plots_dir / "roc_curves.png")
    plt.close("all")
    plot_entropy_histogram(
        entropy_by_model,
        path=str(plots_dir / "predictive_entropy.png"),
    )
    plt.close("all")
    # Keep only probability columns in the JSON-free probability table.
    pd.DataFrame({"y_true": y_test_array, **probabilities}).to_csv(
        results_dir / "test_probabilities.csv", index=False
    )

    # ------------------------------------------------------------------
    # 5. Explainability (SHAP) for Random Forest and MLP
    # ------------------------------------------------------------------
    shap_by_model: dict[str, pd.DataFrame] = {}
    try:
        LOGGER.info("Computing SHAP values for Random Forest (TreeExplainer) ...")
        shap_rf = explain_mod.compute_shap_tree(forest, X_test_t, seed=seed)
        shap_by_model["Random Forest"] = shap_rf
        explain_mod.plot_shap_beeswarm(
            shap_rf,
            X_test_t,
            title="Random Forest: SHAP summary (class 1)",
            path=str(plots_dir / "shap_summary_rf.png"),
        )
        plt.close("all")
    except Exception as exc:  # noqa: BLE001
        message = f"{type(exc).__name__}: {exc}"
        LOGGER.warning("SHAP for Random Forest failed: %s", message)
        status["explainability"]["random_forest_error"] = message

    try:
        LOGGER.info("Computing SHAP values for MLP (PermutationExplainer) ...")
        shap_mlp = explain_mod.compute_shap_permutation(
            mlp.predict_proba,
            X_train_t,
            X_test_t,
            seed=seed,
            n_background=50,
        )
        shap_by_model["PyTorch MLP"] = shap_mlp
        explain_mod.plot_shap_beeswarm(
            shap_mlp,
            X_test_t,
            title="PyTorch MLP: SHAP summary (class 1)",
            path=str(plots_dir / "shap_summary_mlp.png"),
        )
        plt.close("all")
    except Exception as exc:  # noqa: BLE001
        message = f"{type(exc).__name__}: {exc}"
        LOGGER.warning("SHAP for MLP failed: %s", message)
        status["explainability"]["mlp_error"] = message

    if shap_by_model:
        encoded_rows = []
        base_rows = []
        for model_name, values in shap_by_model.items():
            top_encoded = explain_mod.top_k_features(values, k=5)
            top_encoded.insert(0, "model", model_name)
            encoded_rows.append(top_encoded)
            grouped = explain_mod.aggregate_to_base_features(values)
            base_rows.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "rank": np.arange(1, len(grouped) + 1),
                        "feature": grouped.index.astype(str),
                        "mean_abs_shap": grouped.to_numpy(dtype=float),
                    }
                )
            )
        pd.concat(encoded_rows, ignore_index=True).to_csv(
            results_dir / "shap_importance_encoded.csv", index=False
        )
        pd.concat(base_rows, ignore_index=True).to_csv(
            results_dir / "shap_importance_base_features.csv", index=False
        )
        explain_mod.plot_global_importance(
            shap_by_model,
            top_k=10,
            path=str(plots_dir / "shap_global_importance.png"),
        )
        plt.close("all")

    # ------------------------------------------------------------------
    # 6. Status report
    # ------------------------------------------------------------------
    (results_dir / "run_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )

    LOGGER.info("Benchmark finished. Results written to %s", results_dir)
    return metrics_frame


def main() -> int:
    """Entry point for ``python -m src.evaluate``."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    run_benchmark()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
