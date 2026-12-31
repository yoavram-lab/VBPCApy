"""Text categories in the sparse one-hot encoder (issue #21)."""

from __future__ import annotations

import pickle
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from vbpca_py import (
    VBPCA,
    AutoEncoder,
    MissingAwareOneHotEncoder,
    MissingAwareOrdinalEncoder,
    MissingAwareSparseOneHotEncoder,
)

TABLE = np.array(
    [["red", 1.0], ["blue", np.nan], [None, 3.0], ["red", 3.0], [np.nan, 1.0]],
    dtype=object,
)


def _assert_same_cells(left, right):
    left, right = pd.DataFrame(left), pd.DataFrame(right)
    np.testing.assert_array_equal(left.isna(), right.isna())
    observed = ~left.isna().to_numpy()
    assert left.to_numpy()[observed].tolist() == right.to_numpy()[observed].tolist()


@pytest.mark.parametrize("center", [False, True])
def test_mixed_text_and_numbers_round_trip(center):
    encoder = MissingAwareSparseOneHotEncoder(mean_center=center)
    encoded = encoder.fit_transform(TABLE)
    assert sp.issparse(encoded)
    assert encoded.nnz == 7
    assert encoder.categories_ == ["blue", "red", 1.0, 3.0]
    assert encoder.feature_groups_.tolist() == [0, 0, 1, 1]
    assert encoder.get_feature_names_out().tolist() == [
        "x0_blue",
        "x0_red",
        "x1_1.0",
        "x1_3.0",
    ]
    restored = pickle.loads(pickle.dumps(encoder)).inverse_transform(encoded)
    assert restored.dtype == object
    _assert_same_cells(restored, TABLE)


def test_fixed_width_text_and_tables_agree_with_the_dense_encoder():
    rng = np.random.default_rng(0)
    text = rng.choice(["a", "bb", "ccc"], size=(50, 3))
    frame = pd.DataFrame(text, columns=["u", "v", "w"]).mask(rng.random((50, 3)) < 0.2)
    sparse, dense = MissingAwareSparseOneHotEncoder(), MissingAwareOneHotEncoder()
    encoded = sparse.fit_transform(frame).toarray()
    reference = np.nan_to_num(dense.fit_transform(frame))
    order = [
        dense.get_feature_names_out().tolist().index(name)
        for name in sparse.get_feature_names_out()
    ]
    np.testing.assert_array_equal(encoded, reference[:, order])
    np.testing.assert_array_equal(
        MissingAwareSparseOneHotEncoder().fit_transform(text).sum(axis=1), 3
    )


def test_unknown_text_is_ignored_or_refused():
    train = np.array([["a"], ["b"]])
    new = np.array([["b"], ["z"]])
    encoder = MissingAwareSparseOneHotEncoder().fit(train)
    encoded = encoder.transform(new)
    assert encoded.toarray().tolist() == [[0.0, 1.0], [0.0, 0.0]]
    assert encoder.inverse_transform(encoded)[0, 0] == "b"
    strict = MissingAwareSparseOneHotEncoder(handle_unknown="raise").fit(train)
    with pytest.raises(ValueError, match="Unknown category 'z' in sparse column 0"):
        strict.transform(new)
    # A number never matches a text category that prints the same.
    digits = MissingAwareSparseOneHotEncoder().fit(np.array([["1"], ["2"]]))
    assert digits.categories_ == ["1", "2"]
    assert digits.transform(np.array([[1.0]])).nnz == 0


def test_a_column_mixing_text_and_numbers_is_refused():
    with pytest.raises(ValueError, match="column 1 must hold only numbers or only"):
        MissingAwareSparseOneHotEncoder().fit(
            np.array([["a", "b"], ["c", 1.0]], dtype=object)
        )


def test_numeric_objects_still_give_sparse_numbers():
    values = np.array([[2, True], [None, False], [0.0, True]], dtype=object)
    encoder = MissingAwareSparseOneHotEncoder()
    restored = encoder.inverse_transform(encoder.fit_transform(values))
    assert sp.issparse(restored)
    assert encoder.categories_ == [0.0, 2.0, 0.0, 1.0]
    assert restored.nnz == 5
    np.testing.assert_array_equal(restored.toarray(), [[2, 1], [0, 0], [0, 1]])


def test_all_missing_text_column_and_empty_transform():
    encoder = MissingAwareSparseOneHotEncoder().fit(
        np.array([["a", None], ["b", None]], dtype=object)
    )
    assert encoder.feature_groups_.tolist() == [0, 0]
    encoded = encoder.transform(np.array([[None, "new"]], dtype=object))
    assert encoded.shape == (1, 2)
    assert encoded.nnz == 0
    assert pd.isna(encoder.inverse_transform(encoded)).all()


def test_encoded_text_can_be_fitted():
    text = np.random.default_rng(1).choice(["a", "b", "c"], size=(40, 4))
    encoded = MissingAwareSparseOneHotEncoder().fit_transform(text)
    VBPCA(1, maxiters=3, random_state=0).fit(encoded)


@pytest.mark.parametrize(
    "encoder",
    [
        MissingAwareOneHotEncoder(),
        MissingAwareSparseOneHotEncoder(),
        MissingAwareOrdinalEncoder(levels=[["x", "y"]]),
        AutoEncoder(),
    ],
    ids=lambda encoder: type(encoder).__name__,
)
def test_pandas_na_is_missing(encoder):
    values = ["x", None, "y", "x"]
    frame = pd.DataFrame({"a": pd.array(values, dtype="string")})
    restored = encoder.inverse_transform(encoder.fit_transform(frame))
    _assert_same_cells(restored, np.array(values, dtype=object)[:, None])
    assert frame["a"].isna().tolist() == [False, True, False, False]
    restored = encoder.inverse_transform(encoder.fit_transform(frame.to_numpy()))
    _assert_same_cells(restored, np.array(values, dtype=object)[:, None])


def test_centered_indicators_subtract_the_fraction_of_rows():
    # "a" fills two of five rows and "b" one; two rows are missing.
    column = np.array([["a"], ["b"], [None], ["a"], [None]], dtype=object)
    encoded = MissingAwareSparseOneHotEncoder(mean_center=True).fit_transform(column)
    expected = [[0.6, 0.0], [0.0, 0.8], [0.0, 0.0], [0.6, 0.0], [0.0, 0.0]]
    np.testing.assert_allclose(encoded.toarray(), expected)


def test_exact_number_types_are_numbers_and_time_differences_are_refused():
    values = np.array([[Decimal("1.5")], [Fraction(1, 2)], [None]], dtype=object)
    encoder = MissingAwareSparseOneHotEncoder().fit(values)
    assert encoder.categories_ == [0.5, 1.5]
    for dtype in ("datetime64[D]", "timedelta64[D]"):
        with pytest.raises(ValueError, match="column 0 must hold"):
            MissingAwareSparseOneHotEncoder().fit(np.array([[1], [2]], dtype=dtype))


def test_the_smallest_unknown_value_is_named():
    encoder = MissingAwareSparseOneHotEncoder(handle_unknown="raise")
    encoder.fit(np.array([[1.0, 1.0]]))
    with pytest.raises(ValueError, match=r"category 7\.0 in sparse column 0"):
        encoder.transform(np.array([[1.0, 9.0], [8.0, 1.0], [7.0, 1.0]]))
