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
