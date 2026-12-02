"""The array paths score one payment without pandas; every number must be the DataFrame
path's, bit for bit, on the inputs where the two could part: category codes with gaps,
missing categorical values, a forest that subsamples its features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from prism.data.preprocess import UNKNOWN_CODE, RowTransform, transform_features
from prism.models.iforest import IsolationForestModel
from prism.models.xgb import XGBoostModel


def _gapped(n: int = 3000) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    codes = rng.choice([0, 1, 3, 7], n)
    x = rng.normal(size=n)
    y = ((codes == 3) & (x > 0)).astype(int)
    y[:5] = 1
    return pd.DataFrame({"x": x, "z": rng.normal(size=n), "c": codes}), y


def test_xgboost_on_the_array_reads_a_gapped_code_as_its_category():
    X, y = _gapped()
    model = XGBoostModel(categorical_columns=("c",), n_estimators=30).fit(X, y)
    assert model.categories["c"] == [0, 1, 3, 7]
    rows = pd.DataFrame({"x": [1.0, 1.0, -1.0, 0.5, 0.5], "z": [0.0, 0.3, 0.1, 0.2, 0.0], "c": [3, 7, 1, 2, -1]})
    names = list(rows.columns)
    for i in range(len(rows)):
        expected = model.risk_score(rows.iloc[[i]])[0]
        assert model.risk_score_array(rows.iloc[[i]].to_numpy(dtype=np.float64), names)[0] == expected


def test_a_forest_that_subsamples_features_scores_the_same_on_the_array():
    X, _ = _gapped(2000)
    model = IsolationForestModel(categorical_columns=("c",), max_features=0.5, n_estimators=50).fit(X)
    rows = X.head(200)
    names = list(rows.columns)
    for i in range(len(rows)):
        expected = model.risk_score(rows.iloc[[i]])[0]
        assert model.risk_score_array(rows.iloc[[i]].to_numpy(dtype=np.float64), names)[0] == expected


def _preprocessing():
    train = pd.DataFrame({"amount": [10.0, 20.0, 35.0, 50.0], "mcc": ["5411", "5812", "5411", "4829"]})
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=UNKNOWN_CODE, dtype=np.int64)
    encoder.fit(train[["mcc"]].astype(str))
    scaler = StandardScaler().fit(train[["amount"]])
    return encoder, scaler


@pytest.mark.parametrize("value", [None, float("nan"), "5411", "9999", 5411])
def test_the_row_transform_treats_categorical_values_as_the_dataframe_does(value):
    encoder, scaler = _preprocessing()
    names = ["amount", "mcc"]
    row = {"amount": 25.0, "mcc": value}
    expected = transform_features(row, scaler, names, ["amount"], encoder=encoder, categorical_columns=("mcc",))
    compiled = RowTransform(scaler, names, ["amount"], encoder=encoder, categorical_columns=("mcc",))
    assert np.array_equal(compiled(row), expected.to_numpy(dtype=np.float64)[0], equal_nan=True)


def test_the_row_transform_refuses_an_infinite_amount_as_the_scaler_does():
    encoder, scaler = _preprocessing()
    names = ["amount", "mcc"]
    row = {"amount": float("inf"), "mcc": "5411"}
    with pytest.raises(ValueError):
        transform_features(row, scaler, names, ["amount"], encoder=encoder, categorical_columns=("mcc",))
    with pytest.raises(ValueError):
        RowTransform(scaler, names, ["amount"], encoder=encoder, categorical_columns=("mcc",))(row)


@pytest.mark.parametrize("value", [None, float("nan")])
def test_a_missing_value_seen_in_training_gets_the_same_code_on_both_paths(value):
    train = pd.DataFrame({"amount": [10.0, 20.0, 35.0], "mcc": ["5411", None, "4829"]})
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=UNKNOWN_CODE, dtype=np.int64,
                             encoded_missing_value=UNKNOWN_CODE)
    encoder.fit(train[["mcc"]].astype(str))
    scaler = StandardScaler().fit(train[["amount"]])
    names = ["amount", "mcc"]
    row = {"amount": 25.0, "mcc": value}
    expected = transform_features(row, scaler, names, ["amount"], encoder=encoder, categorical_columns=("mcc",))
    compiled = RowTransform(scaler, names, ["amount"], encoder=encoder, categorical_columns=("mcc",))
    assert np.array_equal(compiled(row), expected.to_numpy(dtype=np.float64)[0], equal_nan=True)
