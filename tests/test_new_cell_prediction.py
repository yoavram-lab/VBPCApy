"""Chosen new-row cells agree with independent conditional Gaussian moments."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from vbpca_py import VBPCA, FactorialVBPCA
from vbpca_py import _base_estimator as shared


def _fit(cls, rank=2):
    x = np.random.default_rng(8).normal(size=(20, 5))
    options = (
        {"runtime_tuning": "off", "return_diagnostics": False} if cls is VBPCA else {}
    )
    return cls(
        rank, maxiters=8, niter_broadprior=2, random_state=3, num_cpu=1, **options
    ).fit(x)


def _loading_covariance(model, column):
    if isinstance(model, FactorialVBPCA):
        return np.diag(model.components_variance_[:, column])
    if model._av is None:
        return np.zeros((model.components_.shape[0],) * 2)
    return model._av[column]


def _reference(model, x, row, column):
    q = model.components_.shape[0]
    seen = np.flatnonzero(np.isfinite(x[row]))
    precision = np.eye(q)
    target = np.zeros(q)
    for j in seen:
        w = model.components_[:, j]
        precision += (
            np.outer(w, w) + _loading_covariance(model, j)
        ) / model.noise_variance_
        target += w * (x[row, j] - model.mean_[j]) / model.noise_variance_
    cov = np.linalg.inv(precision)
    mean = cov @ target
    w = model.components_[:, column]
    product_mean = w @ mean
    second = np.trace(
        (np.outer(w, w) + _loading_covariance(model, column))
        @ (cov + np.outer(mean, mean))
    )
    mean_var = (
        model.mean_variance_[column]
        if isinstance(model, FactorialVBPCA)
        else model._muv.reshape(-1)[column]
    )
    return product_mean + model.mean_[column], second - product_mean**2 + mean_var


@pytest.mark.parametrize("cls", [VBPCA, FactorialVBPCA])
@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize(
    "storage", [None, sp.csr_array, sp.csc_array, sp.csr_matrix, sp.csc_matrix]
)
def test_new_cells_match_independent_moments(cls, rank, storage):
    model = _fit(cls, rank)
    x = np.array([
        [0.0, np.nan, 1.2, 0.3, np.nan],
        [np.nan] * 5,
        [2.0, 1.0, 0.0, -1.0, 0.2],
    ])
    original = x.copy()
    rows, columns = [2, 0, 1, 0], [4, 1, 3, 1]
    values = x
    if storage is not None:
        i, j = np.nonzero(np.isfinite(x))
        values = storage((x[i, j], (i, j)), shape=x.shape)
    actual, variance = model.predict_new_cells(
        values, rows, columns, return_variance=True
    )
    expected = np.array([
        _reference(model, x, i, j) for i, j in zip(rows, columns, strict=True)
    ])
    np.testing.assert_allclose(actual, expected[:, 0], atol=1e-12)
    np.testing.assert_allclose(variance, expected[:, 1], atol=1e-12)
    observation_mean, observation_var = model.predict_new_cells(
        values, rows, columns, return_variance=True, variance_kind="observation"
    )
    np.testing.assert_array_equal(observation_mean, actual)
    np.testing.assert_allclose(
        observation_var, variance + model.noise_variance_, atol=1e-12
    )
    np.testing.assert_array_equal(
        model.predict_new_cells(values, rows, columns), actual
    )
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("cls", [VBPCA, FactorialVBPCA])
def test_explicit_mask_and_named_features(cls):
    pd = pytest.importorskip("pandas")
    x = pd.DataFrame(
        np.random.default_rng(7).normal(size=(12, 5)), columns=list("abcde")
    )
    model = _fit(cls).fit(x)
    observed = np.ones(x.shape, dtype=bool)
    observed[0, 2] = False
    expected = model.predict_new_cells(
        x.where(observed), [0], [2], return_variance=True
    )
    actual = model.predict_new_cells(x, [0], [2], mask=observed, return_variance=True)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match=r"feature names|order"):
        model.predict_new_cells(x[x.columns[::-1]], [0], [2])


@pytest.mark.parametrize("cls", [VBPCA, FactorialVBPCA])
def test_output_budget_is_combined_and_blocks_do_not_project_all_rows(cls, monkeypatch):
    model = _fit(cls)
    x = sp.csr_array(np.ones((1000, 5)))
    original = model._project_validated
    calls = []

    def limited(data, **kwargs):
        calls.append(data.shape[0])
        assert data.shape[0] <= 1
        return original(data, **kwargs)

    monkeypatch.setattr(shared, "_MOMENT_BLOCK", 4)
    monkeypatch.setattr(model, "_project_validated", limited)
    model.max_dense_bytes = 32
    mean, var = model.predict_new_cells(x, [999, 0], [2, 3], return_variance=True)
    assert mean.nbytes + var.nbytes == 32
    assert calls == [1, 1]
    mean[:] = -100
    var[:] = -100
    assert np.all(model.predict_new_cells(x, [999, 0], [2, 3]) != -100)
    calls.clear()
    model.max_dense_bytes = 31
    with pytest.raises(ValueError, match="New-row cell prediction outputs"):
        model.predict_new_cells(x, [999, 0], [2, 3], return_variance=True)
    assert not calls
    model.max_dense_bytes = 0
    assert model.predict_new_cells(x, [], [], return_variance=True)[0].shape == (0,)


@pytest.mark.parametrize("cls", [VBPCA, FactorialVBPCA])
@pytest.mark.parametrize(
    ("rows", "columns", "options"),
    [
        ([-1], [0], {}),
        ([0.5], [0], {}),
        ([0], [5], {}),
        ([0, 1], [0], {}),
        ([0], [0], {"variance_kind": "unknown"}),
    ],
)
def test_invalid_requests_fail(cls, rows, columns, options):
    model = _fit(cls)
    with pytest.raises(ValueError):
        model.predict_new_cells(np.ones((3, 5)), rows, columns, **options)
