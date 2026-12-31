"""AutoEncoder infers column kinds in mixed tables from their values (#401)."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from vbpca_py import AutoEncoder


def _frame(n=100):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "region": rng.choice(["a", "b", "c"], n),
        "size": rng.normal(size=n),
        "grade": rng.integers(0, 4, n),
        "serial": np.arange(n),
        "flag": rng.random(n) < 0.5,
    })


@pytest.mark.parametrize("convert", [lambda frame: frame, pd.DataFrame.to_numpy])
def test_mixed_tables_follow_the_values(convert):
    frame = _frame()
    frame.loc[3, "size"] = np.nan
    encoder = AutoEncoder()
    encoded = encoder.fit_transform(convert(frame))
    assert encoder.feature_kinds_ == [
        "categorical",
        "continuous",
        "categorical",
        "continuous",
        "categorical",
    ]
    assert encoded.shape == (100, 3 + 1 + 4 + 1 + 1)
    size = encoder.inverse_transform(encoded)[:, 1].astype(float)
    np.testing.assert_allclose(size, frame["size"])


def test_numeric_columns_agree_with_an_all_numeric_table():
    frame = _frame()[["size", "grade", "serial"]]
    alone = [
        AutoEncoder().fit(frame[[name]].to_numpy()).feature_kinds_[0] for name in frame
    ]
    mixed = AutoEncoder().fit(frame.astype(object).to_numpy()).feature_kinds_
    assert mixed == alone == ["continuous", "categorical", "continuous"]


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        ([1.0, 2.0, 1.0], "continuous"),
        ([1, 2, 1], "categorical"),
        ([1, 2.5, 1], "continuous"),
        ([Decimal("1.5"), Decimal(2), Decimal(1)], "continuous"),
        ([10**30, 1, 2], "categorical"),
        ([True, False, True], "categorical"),
        (["1", "2", "1"], "categorical"),
        ([1.0, "a", 2.0], "categorical"),
        ([np.nan, np.nan, np.nan], "categorical"),
    ],
    ids=str,
)
def test_kinds_of_object_columns(values, kind):
    table = np.empty((3, 2), dtype=object)
    table[:, 0], table[:, 1] = values, ["x", "y", "x"]
    assert AutoEncoder().fit(table).feature_kinds_ == [kind, "categorical"]


def test_declared_kinds_are_kept():
    encoder = AutoEncoder(column_types=["categorical", "categorical"])
    encoder.fit(_frame()[["region", "size"]])
    assert encoder.feature_kinds_ == ["categorical", "categorical"]


@pytest.mark.parametrize(
    "ids",
    [
        10**18 + np.arange(100),
        2**63 + np.arange(100, dtype=np.uint64),
        np.array([10**30 + i for i in range(100)], dtype=object),
        pd.array([None, *range(10**18, 10**18 + 99)], dtype="Int64"),
    ],
    ids=["int64", "uint64", "python", "nullable"],
)
def test_large_integers_are_counted_exactly(ids):
    frame = pd.DataFrame({"id": ids, "text": ["a", "b"] * 50})
    encoder = AutoEncoder()
    assert encoder.fit_transform(frame).shape == (100, 2)
    assert encoder.feature_kinds_ == ["continuous", "categorical"]


def test_few_integers_beyond_the_float_range_are_categories():
    table = np.array([[10**400, "a"], [1, "b"]], dtype=object)
    assert AutoEncoder().fit(table).feature_kinds_ == ["categorical"] * 2


def test_masked_text_does_not_reach_the_scaler():
    table = np.array([["n/a", "a"], [1.5, "b"], [2.5, "a"]], dtype=object)
    mask = np.array([[False, True], [True, True], [True, True]])
    encoder = AutoEncoder()
    encoded = encoder.fit_transform(table, mask=mask)
    assert encoder.feature_kinds_ == ["continuous", "categorical"]
    np.testing.assert_array_equal(np.isnan(encoded[:, 0]), [True, False, False])
    np.testing.assert_array_equal(encoder.transform(table, mask=mask), encoded)
    assert table[0, 0] == "n/a"


def test_declared_levels_keep_a_decimal_column_categorical():
    table = np.array([[0.5, "a"], [1.5, "b"]], dtype=object)
    encoder = AutoEncoder(column_levels=[[0.5, 1.5, 2.5], None])
    assert encoder.fit_transform(table).shape == (2, 4)
