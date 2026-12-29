"""Data loading, cleaning and preprocessing for the UCI Heart Disease dataset.

The benchmark uses the Cleveland subset of the UCI Heart Disease dataset:
303 patients, 13 features and a binary target (presence of heart disease).
The raw file ships with the repository in ``data/processed.cleveland.data``
together with its source attribution, so experiments are fully offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
from urllib.request import urlretrieve

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#: Fixed seed used for every split and every randomized model.
RANDOM_STATE: int = 42
#: Fraction of rows kept in the held-out test set.
TEST_SIZE: float = 0.2

#: Column names of the raw UCI file (the file has no header row).
RAW_COLUMNS: list[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

#: Original feature order as it appears in the raw file.
FEATURE_COLUMNS: list[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

#: Continuous features: median imputation + standard scaling.
NUMERIC_FEATURES: list[str] = ["age", "trestbps", "chol", "thalach", "oldpeak"]

#: Categorical / ordinal-coded features: mode imputation + one-hot encoding.
CATEGORICAL_FEATURES: list[str] = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal",
]

TARGET_COLUMN: str = "num"
TARGET_NAME: str = "disease"

#: Public source of the dataset (UCI Machine Learning Repository).
SOURCE_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
SOURCE_CITATION: str = (
    "Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, J., "
    "Burl, M., & Lee, S. (1989). International application of a new "
    "probability algorithm for the diagnosis of coronary artery disease. "
    "American Journal of Cardiology, 64(5), 304-310. "
    "UCI Machine Learning Repository, Heart Disease dataset."
)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
#: Default location of the bundled raw data file.
DATA_PATH: Path = PROJECT_ROOT / "data" / "processed.cleveland.data"


def load_heart_disease(
    path: str | Path | None = None,
    *,
    download_if_missing: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the Cleveland heart disease data as features and a binary target.

    Missing values in the raw file are coded as ``"?"`` and become ``NaN``.
    The original target ``num`` (0-4) is binarised: ``num > 0`` means disease
    is present and maps to ``1``.

    Args:
        path: Path to the raw data file. Defaults to the bundled copy.
        download_if_missing: Download the file from ``SOURCE_URL`` when the
            path does not exist. Requires network access.

    Returns:
        ``(X, y)`` where ``X`` has the 13 raw feature columns and ``y`` is a
        binary ``pd.Series`` named ``disease``.

    Raises:
        FileNotFoundError: If the file is missing and download is disabled.
    """
    data_path = Path(path) if path is not None else DATA_PATH
    if not data_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(
                f"Data file not found: {data_path}. Restore the bundled file or "
                "pass download_if_missing=True."
            )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(SOURCE_URL, data_path)

    frame = pd.read_csv(data_path, header=None, names=RAW_COLUMNS, na_values="?")
    missing_columns = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in frame]
    if missing_columns:
        raise ValueError(f"Data file is missing columns: {missing_columns}")
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains missing values.")

    X = frame[FEATURE_COLUMNS].astype(float).copy()
    y = (frame[TARGET_COLUMN].astype(float) > 0).astype(int)
    y.name = TARGET_NAME
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split with a fixed seed.

    Args:
        X: Feature frame.
        y: Binary target series.
        test_size: Fraction of rows assigned to the test set.
        seed: Random seed.

    Returns:
        ``X_train, X_test, y_train, y_test``.
    """
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )


def build_preprocessor() -> ColumnTransformer:
    """Build the preprocessing transformer.

    Numeric features are imputed with the training median and standardised.
    Categorical features are imputed with the training mode and one-hot
    encoded. Unseen categories at test time are ignored (all zeros).

    Returns:
        An unfitted scikit-learn ``ColumnTransformer``.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return readable output feature names of a fitted preprocessor.

    One-hot columns such as ``cat__cp_2.0`` become ``cp=2.0`` so that plots
    and tables use names a reader can recognise.
    """
    names: list[str] = []
    for raw_name in preprocessor.get_feature_names_out():
        name = str(raw_name)
        if name.startswith("num__"):
            names.append(name.split("__", 1)[1])
        elif name.startswith("cat__"):
            stripped = name.split("__", 1)[1]
            base = next(
                (f for f in CATEGORICAL_FEATURES if stripped.startswith(f + "_")),
                None,
            )
            if base is None:
                names.append(stripped)
            else:
                names.append(f"{base}={stripped[len(base) + 1:]}")
        else:
            names.append(name)
    return names


def fit_preprocessor(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[ColumnTransformer, pd.DataFrame, pd.DataFrame]:
    """Fit the preprocessor on the training set and transform both splits.

    Fitting only on ``X_train`` prevents information leakage from the test set.

    Returns:
        ``(preprocessor, X_train_transformed, X_test_transformed)`` where the
        transformed frames keep readable column names.
    """
    preprocessor = build_preprocessor()
    train_array = preprocessor.fit_transform(X_train)
    test_array = preprocessor.transform(X_test)
    columns = get_feature_names(preprocessor)
    X_train_t = pd.DataFrame(train_array, columns=columns, index=X_train.index)
    X_test_t = pd.DataFrame(test_array, columns=columns, index=X_test.index)
    return preprocessor, X_train_t, X_test_t


def dataset_summary(X: pd.DataFrame, y: pd.Series) -> dict[str, object]:
    """Return basic descriptive statistics used by the EDA notebook."""
    return {
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "positive_rate": float(y.mean()),
        "n_positive": int(y.sum()),
        "n_negative": int((1 - y).sum()),
        "missing_per_feature": {k: int(v) for k, v in X.isna().sum().items()},
    }
