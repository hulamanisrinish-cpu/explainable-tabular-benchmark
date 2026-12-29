"""Unit tests for data loading, splitting and preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_preprocessor,
    dataset_summary,
    fit_preprocessor,
    get_feature_names,
    load_heart_disease,
    split_data,
)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.Series]:
    return load_heart_disease()


def test_load_heart_disease_shape_and_columns(data):
    X, y = data
    assert X.shape == (303, 13)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(y) == 303
    assert y.name == "disease"


def test_target_is_binary(data):
    _, y = data
    assert set(y.unique()) == {0, 1}
    assert y.sum() == 139
    assert y.dtype.kind == "i"


def test_missing_values_are_parsed_as_nan(data):
    X, _ = data
    # The raw Cleveland file codes missing values as "?" in ca and thal.
    assert int(X["ca"].isna().sum()) == 4
    assert int(X["thal"].isna().sum()) == 2
    assert int(X.isna().sum().sum()) == 6


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_heart_disease(Path("does_not_exist.data"))


def test_stratified_split_is_deterministic_and_disjoint(data):
    X, y = data
    X_train_a, X_test_a, y_train_a, y_test_a = split_data(X, y, seed=42)
    X_train_b, X_test_b, y_train_b, y_test_b = split_data(X, y, seed=42)

    pd.testing.assert_frame_equal(X_train_a, X_train_b)
    pd.testing.assert_series_equal(y_test_a, y_test_b)
    assert len(X_train_a) + len(X_test_a) == 303
    assert abs(len(X_test_a) / 303 - 0.2) < 0.01

    overlap = set(X_train_a.index) & set(X_test_a.index)
    assert overlap == set()

    # Stratification keeps the positive rate close across the two splits.
    assert abs(y_train_a.mean() - y.mean()) < 0.02
    assert abs(y_test_a.mean() - y.mean()) < 0.05


def test_preprocessor_handles_missing_values_and_scales(data):
    X, y = data
    X_train, X_test, _, _ = split_data(X, y)
    preprocessor, X_train_t, X_test_t = fit_preprocessor(X_train, X_test)

    assert not X_train_t.isna().any().any()
    assert not X_test_t.isna().any().any()
    assert X_train_t.shape[1] == X_test_t.shape[1] == len(get_feature_names(preprocessor))
    assert list(X_train_t.columns) == list(X_test_t.columns)

    # Numeric columns are standardised on the training set.
    for column in NUMERIC_FEATURES:
        assert abs(float(X_train_t[column].mean())) < 1e-6
        assert abs(float(X_train_t[column].std(ddof=0)) - 1.0) < 1e-6

    # Fitting on train only: scaling parameters come from the training data.
    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    assert np.allclose(scaler.mean_, X_train[NUMERIC_FEATURES].mean().to_numpy(float))


def test_feature_names_are_readable(data):
    X, y = data
    X_train, X_test, _, _ = split_data(X, y)
    preprocessor, X_train_t, _ = fit_preprocessor(X_train, X_test)
    names = get_feature_names(preprocessor)
    assert all("__" not in name for name in names)
    assert all(not name.startswith("cat_") for name in names)
    # One-hot columns use the "feature=value" form.
    one_hot = [name for name in names if "=" in name]
    assert len(one_hot) > 0
    assert any(name.startswith("cp=") for name in one_hot)
    assert list(X_train_t.columns) == names


def test_unseen_category_is_ignored(data):
    X, y = data
    X_train, X_test, _, _ = split_data(X, y)
    preprocessor, _, _ = fit_preprocessor(X_train, X_test)

    X_unseen = X_test.copy()
    X_unseen.loc[X_unseen.index[0], "cp"] = 99.0
    transformed = preprocessor.transform(X_unseen)
    assert np.isfinite(transformed).all()
    assert transformed.shape[0] == len(X_unseen)


def test_build_preprocessor_columns():
    preprocessor = build_preprocessor()
    transformers = {name: (pipeline, columns) for name, pipeline, columns in preprocessor.transformers}
    assert set(transformers) == {"num", "cat"}
    numeric, numeric_columns = transformers["num"]
    categorical, categorical_columns = transformers["cat"]
    assert numeric.named_steps["imputer"].strategy == "median"
    assert categorical.named_steps["imputer"].strategy == "most_frequent"
    assert list(numeric_columns) == NUMERIC_FEATURES
    assert list(categorical_columns) == CATEGORICAL_FEATURES
    assert set(CATEGORICAL_FEATURES) | set(NUMERIC_FEATURES) == set(FEATURE_COLUMNS)


def test_dataset_summary(data):
    X, y = data
    summary = dataset_summary(X, y)
    assert summary["n_rows"] == 303
    assert summary["n_features"] == 13
    assert summary["n_positive"] == 139
    assert summary["n_negative"] == 164
    assert 0.0 < summary["positive_rate"] < 1.0
    assert summary["missing_per_feature"]["ca"] == 4
    assert summary["missing_per_feature"]["thal"] == 2
    assert summary["missing_per_feature"]["age"] == 0
