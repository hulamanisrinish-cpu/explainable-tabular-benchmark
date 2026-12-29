"""Model definitions: Random Forest, PyTorch MLP and TabTune wrappers."""

from __future__ import annotations

import copy
import logging
import random
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)

#: Fixed seed used by every model in this module.
RANDOM_STATE: int = 42
#: Fraction of the training set held out for MLP early stopping.
MLP_VALIDATION_SIZE: float = 0.15


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Seed Python, NumPy and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_random_forest(
    seed: int = RANDOM_STATE, n_estimators: int = 500
) -> RandomForestClassifier:
    """Create the Random Forest baseline.

    Args:
        seed: Random seed for bootstrapping and feature sampling.
        n_estimators: Number of trees.

    Returns:
        An unfitted ``RandomForestClassifier``.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
        bootstrap=True,
    )


class TorchMLP(nn.Module):
    """Fully connected binary classifier with dropout after each hidden layer.

    Dropout stays active during Monte Carlo dropout inference, which is why
    it is kept inside the module instead of using an external wrapper.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers.append(nn.Linear(previous, int(width)))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            previous = int(width)
        layers.append(nn.Linear(previous, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one logit per row."""
        return self.net(x).squeeze(-1)


class MLPClassifier:
    """PyTorch MLP for binary classification with early stopping.

    The model is trained with ``BCEWithLogitsLoss`` and Adam. A stratified
    validation split is carved out of the training data, the best validation
    checkpoint is restored at the end, and loss/accuracy are logged per epoch
    in ``history_``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        max_epochs: int = 200,
        patience: int = 15,
        seed: int = RANDOM_STATE,
        device: str = "cpu",
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.seed = int(seed)
        self.device = torch.device(device)

        set_global_seed(self.seed)
        self.net = TorchMLP(self.input_dim, self.hidden_dims, self.dropout).to(self.device)

        self.history_: list[dict[str, float]] = []
        self.epochs_trained_: int = 0
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("nan")
        self.stopped_early_: bool = False
        self.classes_: np.ndarray = np.array([0, 1])
        self._is_fitted: bool = False

    @staticmethod
    def _to_tensor(array: np.ndarray | pd.DataFrame, device: torch.device) -> torch.Tensor:
        return torch.as_tensor(np.asarray(array, dtype=np.float32), device=device)

    def _evaluate(self, X_t: torch.Tensor, y_t: torch.Tensor) -> tuple[float, float]:
        """Return (mean BCE loss, accuracy) of the network in eval mode."""
        self.net.eval()
        criterion = nn.BCEWithLogitsLoss(reduction="sum")
        with torch.no_grad():
            logits = self.net(X_t)
            loss = float(criterion(logits, y_t).item() / max(len(y_t), 1))
            accuracy = float(((logits >= 0.0).float() == y_t).float().mean().item())
        return loss, accuracy

    def fit(
        self,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray | pd.Series,
        X_val: np.ndarray | pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> "MLPClassifier":
        """Train with early stopping on validation log loss.

        Args:
            X_train: Training features (already preprocessed).
            y_train: Binary training labels.
            X_val: Optional validation features. When omitted, a stratified
                ``MLP_VALIDATION_SIZE`` fraction of the training data is used.
            y_val: Optional validation labels (required with ``X_val``).

        Returns:
            The fitted classifier.
        """
        if (X_val is None) != (y_val is None):
            raise ValueError("Pass both X_val and y_val, or neither.")

        set_global_seed(self.seed)
        y_array = np.asarray(y_train, dtype=np.float32).reshape(-1)
        if X_val is None:
            X_tr, X_va, y_tr, y_va = train_test_split(
                np.asarray(X_train, dtype=np.float32),
                y_array,
                test_size=MLP_VALIDATION_SIZE,
                random_state=self.seed,
                stratify=y_array.astype(int),
            )
        else:
            X_tr = np.asarray(X_train, dtype=np.float32)
            y_tr = y_array
            X_va = np.asarray(X_val, dtype=np.float32)
            y_va = np.asarray(y_val, dtype=np.float32).reshape(-1)

        X_tr_t = self._to_tensor(X_tr, self.device)
        y_tr_t = self._to_tensor(y_tr, self.device)
        X_va_t = self._to_tensor(X_va, self.device)
        y_va_t = self._to_tensor(y_va, self.device)

        generator = torch.Generator().manual_seed(self.seed)
        n_train = len(X_tr_t)
        # A tiny data set can have fewer rows than batch_size.
        batch_size = max(1, min(self.batch_size, n_train))

        optimizer = torch.optim.Adam(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.BCEWithLogitsLoss()

        self.history_ = []
        self.best_val_loss_ = float("inf")
        self.best_epoch_ = 0
        self.stopped_early_ = False
        best_state: dict[str, torch.Tensor] | None = None
        epochs_without_improvement = 0

        for epoch in range(1, self.max_epochs + 1):
            permutation = torch.randperm(n_train, generator=generator)
            self.net.train()
            running_loss = 0.0
            correct = 0
            for start in range(0, n_train, batch_size):
                indices = permutation[start : start + batch_size]
                batch_x = X_tr_t[indices]
                batch_y = y_tr_t[indices]

                optimizer.zero_grad()
                logits = self.net(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                batch_len = len(indices)
                running_loss += float(loss.item()) * batch_len
                correct += int(((logits >= 0.0).float() == batch_y).sum().item())

            train_loss = running_loss / n_train
            train_accuracy = correct / n_train
            val_loss, val_accuracy = self._evaluate(X_va_t, y_va_t)

            self.history_.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                }
            )
            self.epochs_trained_ = epoch

            if val_loss < self.best_val_loss_ - 1e-6:
                self.best_val_loss_ = val_loss
                self.best_epoch_ = epoch
                best_state = copy.deepcopy(self.net.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    self.stopped_early_ = True
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self._is_fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("MLPClassifier must be fitted before prediction.")

    def predict_proba(
        self, X: np.ndarray | pd.DataFrame, *, batch_size: int = 512
    ) -> np.ndarray:
        """Predict class probabilities with dropout disabled.

        Returns:
            Array of shape ``(n_samples, 2)`` with columns for classes 0 and 1.
        """
        self._check_fitted()
        X_t = self._to_tensor(X, self.device)
        self.net.eval()
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_t), batch_size):
                logits = self.net(X_t[start : start + batch_size])
                p1 = torch.sigmoid(logits).cpu().numpy()
                outputs.append(np.column_stack([1.0 - p1, p1]))
        return np.concatenate(outputs, axis=0)

    def predict(
        self, X: np.ndarray | pd.DataFrame, *, threshold: float = 0.5
    ) -> np.ndarray:
        """Return hard binary predictions at the given threshold."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def mc_dropout_predict_proba(
        self,
        X: np.ndarray | pd.DataFrame,
        *,
        n_samples: int = 100,
        seed: int = RANDOM_STATE,
    ) -> np.ndarray:
        """Monte Carlo dropout: average probabilities over stochastic passes.

        Dropout is enabled for each forward pass. The global PyTorch RNG state
        is restored afterwards so later code keeps its reproducibility.

        Args:
            X: Preprocessed features.
            n_samples: Number of stochastic forward passes.
            seed: Base seed for the dropout masks.

        Returns:
            Array of shape ``(n_samples, n_rows, 2)``.
        """
        self._check_fitted()
        if n_samples < 1:
            raise ValueError("n_samples must be at least 1.")
        X_t = self._to_tensor(X, self.device)
        rng_state = torch.get_rng_state()
        was_training = self.net.training
        samples: list[np.ndarray] = []
        try:
            self.net.train()  # dropout active; the network has no batch norm
            with torch.no_grad():
                for index in range(n_samples):
                    torch.manual_seed(seed + index)
                    logits = self.net(X_t)
                    p1 = torch.sigmoid(logits).cpu().numpy()
                    samples.append(np.column_stack([1.0 - p1, p1]))
        finally:
            self.net.train(was_training)
            torch.set_rng_state(rng_state)
        return np.stack(samples, axis=0)


# ---------------------------------------------------------------------------
# TabTune wrappers
# ---------------------------------------------------------------------------

#: Models tried in order for both inference and fine-tuning.
#: OrionMSP is first because, with TabTune 0.2.5 on Windows, its checkpoint
#: loads with default settings. TabPFN needs ``memory_saving_mode=False``
#: there (see :func:`build_tabtune_classifier`).
TABTUNE_CANDIDATES: tuple[str, ...] = ("OrionMSP", "TabPFN")


class TabTuneClassifier:
    """Thin wrapper around ``tabtune.TabularPipeline`` for binary tabular data.

    TabTune performs its own model-aware preprocessing, so this wrapper takes
    the raw feature frame (not the scikit-learn preprocessor output).
    TabTune is imported lazily so that the rest of the package, and the unit
    tests, do not need it installed.
    """

    def __init__(
        self,
        model_name: str = "OrionMSP",
        strategy: str = "inference",
        *,
        seed: int = RANDOM_STATE,
        tuning_params: dict[str, Any] | None = None,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.strategy = strategy
        self.seed = seed
        self.tuning_params = dict(tuning_params or {})
        self.model_params = dict(model_params or {})
        self.pipeline: Any | None = None
        self.classes_: np.ndarray | None = None
        self.backend_version: str = "unknown"

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "TabTuneClassifier":
        """Fit the TabTune pipeline (in-context setup or fine-tuning)."""
        import tabtune
        from tabtune import TabularPipeline

        self.backend_version = getattr(tabtune, "__version__", "unknown")
        params = dict(self.tuning_params)
        params.setdefault("device", "cpu")
        pipeline = TabularPipeline(
            model_name=self.model_name,
            task_type="classification",
            tuning_strategy=self.strategy,
            tuning_params=params,
            model_params=self.model_params,
            cache=None,
        )
        pipeline.fit(X_train, y_train)
        self.pipeline = pipeline
        classes = _tabtune_class_labels(pipeline, y_train)
        self.classes_ = np.asarray(classes)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities aligned to classes ``[0, 1]``."""
        if self.pipeline is None or self.classes_ is None:
            raise RuntimeError("TabTuneClassifier must be fitted before prediction.")
        proba = np.asarray(self.pipeline.predict_proba(X), dtype=float)
        if proba.ndim == 1:
            proba = np.column_stack([1.0 - proba, proba])
        if proba.shape[1] != 2:
            raise ValueError(f"Expected binary probabilities, got shape {proba.shape}.")
        labels = list(self.classes_)
        if labels == [1, 0] or labels == [1.0, 0.0]:
            proba = proba[:, ::-1]
        elif labels != [0, 1] and labels != [0.0, 1.0]:
            raise ValueError(f"Unexpected class order from TabTune: {labels}")
        proba = np.clip(proba, 0.0, 1.0)
        proba = proba / np.clip(proba.sum(axis=1, keepdims=True), 1e-12, None)
        return proba

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return hard binary predictions."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _tabtune_class_labels(pipeline: Any, y_train: pd.Series) -> list[Any]:
    """Recover the class order used by a fitted TabTune pipeline's probabilities."""
    candidates: list[Any] = [
        getattr(pipeline, "classes_", None),
        getattr(getattr(pipeline, "model", None), "classes_", None),
        getattr(getattr(getattr(pipeline, "model", None), "y_encoder_", None), "classes_", None),
    ]
    custom = getattr(getattr(pipeline, "processor", None), "custom_preprocessor_", None)
    encoder = getattr(custom, "label_encoder_", None)
    candidates.append(getattr(encoder, "classes_", None))
    for candidate in candidates:
        if candidate is not None:
            values = list(candidate)
            if len(values) == 2:
                return values
    LOGGER.warning("Could not read TabTune class order; assuming sorted labels [0, 1].")
    return sorted(pd.unique(y_train).tolist())


def build_tabtune_classifier(
    model_name: str = "OrionMSP",
    strategy: str = "inference",
    *,
    seed: int = RANDOM_STATE,
    epochs: int = 1,
    learning_rate: float = 2e-6,
    support_size: int = 48,
    query_size: int = 32,
    n_episodes: int = 16,
) -> TabTuneClassifier:
    """Create a configured TabTune classifier.

    Fine-tuning uses TabTune's episodic meta-learning loop. TabTune's own
    default is 1000 episodes for 5 epochs, which needs about an hour per
    epoch on a laptop CPU for OrionMSP; the defaults here are a deliberately
    small budget (see the README limitations).

    TabPFN receives ``memory_saving_mode=False`` in its model parameters. With
    TabTune 0.2.5 on Windows, the default ``"auto"`` mode reaches
    ``from tabpfn.utils import get_total_memory_windows`` inside the vendored
    TabPFN memory estimator, which raises ``ModuleNotFoundError`` because the
    standalone ``tabpfn`` package is not installed. Disabling the memory
    saving path avoids that code path.

    Args:
        model_name: TabTune model name (``"OrionMSP"`` or ``"TabPFN"``).
        strategy: ``"inference"`` (zero-shot) or ``"finetune"``.
        seed: Random seed forwarded to TabTune where supported.
        epochs: Fine-tuning epochs (ignored for inference).
        learning_rate: Fine-tuning learning rate (ignored for inference).
        support_size: Support rows per fine-tuning episode.
        query_size: Query rows per fine-tuning episode.
        n_episodes: Number of fine-tuning episodes per epoch.

    Returns:
        An unfitted :class:`TabTuneClassifier`.
    """
    model_params: dict[str, Any] = {"random_state": seed}
    if model_name == "TabPFN":
        model_params["memory_saving_mode"] = False
    if strategy == "inference":
        tuning_params: dict[str, Any] = {"device": "cpu"}
    elif strategy == "finetune":
        tuning_params = {
            "device": "cpu",
            "epochs": epochs,
            "learning_rate": learning_rate,
            "finetune_mode": "meta-learning",
            "support_size": support_size,
            "query_size": query_size,
            "n_episodes": n_episodes,
            "show_progress": False,
        }
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")
    return TabTuneClassifier(
        model_name=model_name,
        strategy=strategy,
        seed=seed,
        tuning_params=tuning_params,
        model_params=model_params,
    )
