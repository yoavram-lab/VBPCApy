"""VBPCA.predict_cells agrees with the full reconstruction (#20)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from vbpca_py import VBPCA, _base_estimator, estimators

FAST = {"maxiters": 30, "niter_broadprior": 5, "random_state": 0, "num_cpu": 1}


def _data(missing=0.3):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 3)) @ rng.normal(size=(3, 9)) + 2.0
    x += 0.3 * rng.normal(size=x.shape)
    x[:20][rng.random((20, 9)) < missing] = np.nan
    return x


def _sparse(x):
    rows, columns = np.nonzero(~np.isnan(x))
    return sp.csr_array((x[rows, columns], (rows, columns)), shape=x.shape)


@pytest.mark.parametrize(
    ("convert", "options"),
    [
        (np.asarray, {}),
        (np.asarray, {"n_components": 0}),
        (np.asarray, {"uniquesv": True}),
        (np.asarray, {"bias": False}),
        (np.asarray, {"compat_mode": "strict_legacy"}),
        (np.nan_to_num, {}),
        (_sparse, {}),
        (_sparse, {"uniquesv": True}),
    ],
)
def test_all_cells_match_the_diagnostics(monkeypatch, convert, options):
    monkeypatch.setattr(_base_estimator, "_CELL_BLOCK", 50)
    monkeypatch.setattr(estimators, "_COVARIANCE_BLOCK", 70)
    x = convert(_data())
    options = {"n_components": 3, **options}
    model = VBPCA(return_diagnostics=True, **options, **FAST).fit(x)
    rows, columns = (index.ravel() for index in np.indices(x.shape))
    values, variances = model.predict_cells(rows, columns, return_variance=True)
    expected = model.inverse_transform(model.scores_)
    np.testing.assert_allclose(values.reshape(x.shape), expected, atol=1e-12)
    np.testing.assert_allclose(variances.reshape(x.shape), model.variance_, rtol=1e-10)
    only_values = model.predict_cells(rows, columns)
    np.testing.assert_array_equal(only_values, values)


def test_works_without_diagnostics_and_keeps_the_order():
    x = _data()
    full = VBPCA(3, return_diagnostics=True, **FAST).fit(x)
    small = VBPCA(3, return_diagnostics=False, **FAST).fit(x)
    assert small.variance_ is None
    rows, columns = [5, 0, 5, 39], [8, 0, 8, 2]
    _, variances = small.predict_cells(rows, columns, return_variance=True)
    np.testing.assert_allclose(variances, full.variance_[rows, columns], rtol=1e-10)
    assert small.predict_cells([], []).shape == (0,)


@pytest.mark.parametrize(
    ("rows", "columns"),
    [([0], [0, 1]), ([-1], [0]), ([40], [0]), ([0], [9]), ([0.5], [0]), ([[0]], [[0]])],
)
def test_invalid_coordinates(rows, columns):
    model = VBPCA(2, **FAST).fit(_data())
    with pytest.raises(ValueError, match=r"rows|columns"):
        model.predict_cells(rows, columns)
