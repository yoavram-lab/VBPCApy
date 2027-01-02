"""Factorial-posterior PCA (VBPCAd): equations, invariances and interface (#16)."""

from __future__ import annotations

import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

from vbpca_py import VBPCA, FactorialVBPCA, MissingAwareStandardScaler, factorial
from vbpca_py._factorial import (
    CompressedRows,
    FactorialPriors,
    FactorialState,
    _rescale,
    align_to_principal_axes,
    iterate,
    still_growing,
    update_scores,
)

NOISE = 0.7


def _data(seed=0, shape=(60, 20), rank=3, missing=0.3, noise=0.4):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(shape[0], rank)) @ rng.normal(size=(rank, shape[1]))
    x = signal + noise * rng.normal(size=shape)
    x[rng.random(shape) < missing] = np.nan
    return x, signal


def _sparse(x):
    rows, columns = np.nonzero(~np.isnan(x))
    return sp.csr_matrix((x[rows, columns], (rows, columns)), shape=x.shape)


def _state(rng, n, p, k):
    return FactorialState(
        scores=rng.normal(size=(n, k)),
        scores_var=rng.uniform(0.1, 0.5, size=(n, k)),
        loadings=rng.normal(size=(p, k)),
        loadings_var=rng.uniform(0.01, 0.2, size=(p, k)),
        mean=rng.normal(size=p),
        mean_var=rng.uniform(0.01, 0.1, size=p),
        prior_var=rng.uniform(0.5, 2.0, size=k),
        mean_prior_var=1.3,
        noise_var=NOISE,
    )


def _kl(mean, var, prior):
    return 0.5 * np.sum((mean**2 + var) / prior - 1.0 - np.log(var / prior))


def _objective(x, state, priors):
    """Negative ELBO and penalties, from the model rather than the solver."""
    total = 0.0
    for i, j in np.argwhere(~np.isnan(x)):
        s, sv = state.scores[i], state.scores_var[i]
        w, wv = state.loadings[j], state.loadings_var[j]
        error = (x[i, j] - s @ w - state.mean[j]) ** 2 + state.mean_var[j]
        error += np.sum((s**2 + sv) * (w**2 + wv) - s**2 * w**2)
        total += 0.5 * (np.log(2 * np.pi * state.noise_var) + error / state.noise_var)
    total += _kl(state.scores, state.scores_var, 1.0)
    total += _kl(state.loadings, state.loadings_var, state.prior_var)
    total += _kl(state.mean, state.mean_var, state.mean_prior_var)
    for prior in (*state.prior_var, state.mean_prior_var):
        total += priors.hp_vb * np.log(prior) + priors.hp_va / prior
    return total + priors.hp_v * (np.log(state.noise_var) + 1.0 / state.noise_var)


@pytest.mark.parametrize("hyper", [(0.0, 0.0, 0.0), (0.3, 0.2, 0.4)])
def test_objective_matches_the_model_and_never_increases(hyper):
    x, _ = _data(shape=(15, 9))
    state = _state(np.random.default_rng(1), 15, 9, 3)
    priors = FactorialPriors(*hyper, warmup=0)
    rows = CompressedRows.from_csr(_sparse(x))
    columns = CompressedRows.from_csr(sp.csr_matrix(_sparse(x).T))
    previous = _objective(x, state, priors)
    for _ in range(8):
        value = iterate(rows, columns, state, priors, adapt=True, bias=True, num_cpu=1)
        assert value == pytest.approx(_objective(x, state, priors), rel=1e-10)
        assert value <= previous + 1e-9 * abs(previous)
        previous = value


def test_score_update_is_the_coordinate_minimum():
    x, _ = _data(shape=(12, 9))
    state = _state(np.random.default_rng(2), 12, 9, 3)
    priors = FactorialPriors(0.0, 0.0, 0.0, warmup=0)
    update_scores(CompressedRows.from_csr(_sparse(x)), state, num_cpu=1)
    best = _objective(x, state, priors)
    # The last component was updated last, so nothing has moved since.
    for array in (state.scores, state.scores_var):
        for factor in (0.99, 1.01):
            kept = array[:, -1].copy()
            array[:, -1] *= factor
            assert _objective(x, state, priors) > best
            array[:, -1] = kept


def test_recovers_signal_like_the_full_posterior():
    x, signal = _data(shape=(200, 40), missing=0.5)
    factorial = FactorialVBPCA(10, random_state=0).fit(x)
    full = VBPCA(10, random_state=0, num_cpu=1, runtime_tuning="off").fit(x)
    assert factorial.converged_
    assert factorial.effective_rank() == full.effective_rank() == 3
    hidden = np.isnan(x)
    error = [
        np.sqrt(np.mean((m.inverse_transform(m.scores_) - signal)[hidden] ** 2))
        for m in (factorial, full)
    ]
    assert error[0] < 1.05 * error[1] < 0.3
    assert factorial.noise_variance_ == pytest.approx(0.16, rel=0.1)


def test_result_does_not_depend_on_threads_or_storage():
    x, _ = _data()
    reference = FactorialVBPCA(5, random_state=0, num_cpu=1).fit(x)
    for other in (
        FactorialVBPCA(5, random_state=0, num_cpu=4).fit(x),
        FactorialVBPCA(5, random_state=0, num_cpu=1).fit(_sparse(x)),
        FactorialVBPCA(5, random_state=0, num_cpu=1).fit(_sparse(x).tocsc()),
        FactorialVBPCA(5, random_state=0, num_cpu=1).fit(
            np.where(np.isnan(x), 9.0, x), mask=~np.isnan(x)
        ),
    ):
        np.testing.assert_array_equal(other.components_, reference.components_)
        np.testing.assert_array_equal(
            other.scores_variance_, reference.scores_variance_
        )


@pytest.mark.parametrize("scale", [1e-4, 1e4])
def test_units_do_not_change_the_fit(scale):
    x, _ = _data()
    unit = FactorialVBPCA(6, random_state=0).fit(x)
    scaled = FactorialVBPCA(6, random_state=0).fit(scale * x)
    assert scaled.n_iter_ == unit.n_iter_
    for name, power in (
        ("components_", 1),
        ("components_variance_", 2),
        ("scores_", 0),
        ("scores_variance_", 0),
        ("mean_", 1),
        ("mean_variance_", 2),
        ("noise_variance_", 2),
        ("prior_variances_", 2),
        ("component_relevance_", 0),
        ("objective_", 0),
    ):
        expected = np.asarray(getattr(unit, name)) * scale**power
        np.testing.assert_allclose(
            getattr(scaled, name),
            expected,
            rtol=1e-6,
            atol=1e-6 * np.max(np.abs(expected)),
            err_msg=name,
        )


@pytest.mark.parametrize("offset", [1e4, 1e9])
def test_a_large_offset_does_not_hide_the_signal(offset):
    x, signal = _data()
    model = FactorialVBPCA(4, random_state=0).fit(x + offset)
    assert model.effective_rank() == 3
    error = model.inverse_transform(model.scores_) - offset - signal
    assert np.sqrt(np.mean(error**2)) < 0.3


def test_published_components_are_ordered_and_keep_their_priors():
    x, _ = _data()
    model = FactorialVBPCA(6, random_state=0, hp_va=0.0, hp_vb=0.0).fit(x)
    size = np.linalg.norm(model.components_, axis=1) * np.linalg.norm(
        model.scores_, axis=0
    )
    assert np.all(np.diff(size) <= 0)
    np.testing.assert_allclose(model.component_relevance_, size / size.sum())
    # Without hyperparameters a prior variance is its loadings' mean square.
    np.testing.assert_allclose(
        model.prior_variances_,
        np.mean(model.components_**2 + model.components_variance_, axis=1),
    )


def test_rescaling_and_prior_updates_are_optimal():
    x, _ = _data(shape=(15, 9))
    priors = FactorialPriors(0.3, 0.2, 0.4, warmup=0)
    state = _state(np.random.default_rng(1), 15, 9, 3)
    before = _objective(x, state, priors)
    divergence = _kl(state.loadings, state.loadings_var, state.prior_var)
    _rescale(state, priors)
    after = _kl(state.loadings, state.loadings_var, state.prior_var)
    assert after == pytest.approx(divergence, rel=1e-12)
    best = _objective(x, state, priors)
    assert best < before
    for factor in (0.99, 1.01):
        other = copy.deepcopy(state)
        other.scores[:, 0] /= factor
        other.scores_var[:, 0] /= factor**2
        other.loadings[:, 0] *= factor
        other.loadings_var[:, 0] *= factor**2
        other.prior_var[0] *= factor**2
        assert _objective(x, other, priors) > best
    rows = CompressedRows.from_csr(_sparse(x))
    columns = CompressedRows.from_csr(sp.csr_matrix(_sparse(x).T))
    iterate(rows, columns, state, priors, adapt=True, bias=True, num_cpu=1)
    best = _objective(x, state, priors)
    # Prior and noise variances are updated last, so each is at its optimum.
    for name in ("prior_var", "mean_prior_var", "noise_var"):
        for factor in (0.99, 1.01):
            other = copy.deepcopy(state)
            setattr(other, name, getattr(other, name) * factor)
            assert _objective(x, other, priors) > best, name


def test_objective_trace_decreases_after_the_broad_prior():
    x, _ = _data(missing=0.6)
    model = FactorialVBPCA(8, random_state=1, tol=0.0, maxiters=300).fit(x)
    trace = model.objective_[model.niter_broadprior + 1 :]
    assert np.max(np.diff(trace)) < 1e-9 * abs(trace[0])
    assert model.n_iter_ == model.objective_.size


def test_transform_solves_the_conditional_problem():
    x, _ = _data(seed=3)
    model = FactorialVBPCA(4, random_state=0, tol=1e-9, maxiters=5000).fit(x)
    new = _data(seed=4)[0][:7]
    new[0] = np.nan
    projected = model.transform(new)
    np.testing.assert_array_equal(projected[0], 0.0)
    for row, actual in zip(new[1:], projected[1:], strict=True):
        seen = ~np.isnan(row)
        w, var = model.components_[:, seen].T, model.components_variance_[:, seen].T
        precision = w.T @ w + np.diag(var.sum(axis=0) + model.noise_variance_)
        expected = np.linalg.solve(precision, w.T @ (row - model.mean_)[seen])
        np.testing.assert_allclose(actual, expected, atol=1e-8)


def _exact_scores(model, row):
    seen = ~np.isnan(row)
    w, var = model.components_[:, seen].T, model.components_variance_[:, seen].T
    precision = w.T @ w + np.diag(var.sum(axis=0) + model.noise_variance_)
    return np.linalg.solve(precision, w.T @ (row - model.mean_)[seen])


def test_transform_is_exact_when_loadings_are_nearly_collinear():
    # Updating scores in turn was still off by more than 1 after 1000 sweeps.
    x, _ = _data(shape=(200, 40), rank=8, missing=0.7, noise=0.01)
    model = FactorialVBPCA(8, random_state=0).fit(x)
    projected = model.transform(x)
    exact = np.array([_exact_scores(model, row) for row in x])
    np.testing.assert_allclose(projected, exact, atol=1e-8)
    # A row's result does not depend on the other rows.
    mixed = np.vstack([x[:5], 1e6 * np.nan_to_num(x[5:6])])
    np.testing.assert_allclose(model.transform(mixed)[:5], projected[:5], atol=1e-10)


def test_fit_transform_uses_the_mask_twice():
    x, _ = _data()
    filled, mask = np.where(np.isnan(x), 99.0, x), ~np.isnan(x)
    expected = FactorialVBPCA(3, random_state=0).fit(x).transform(x)
    actual = FactorialVBPCA(3, random_state=0).fit_transform(filled, mask=mask)
    np.testing.assert_array_equal(actual, expected)


def test_principal_axes_keep_the_reconstruction():
    state = _state(np.random.default_rng(3), 30, 12, 4)
    before = state.scores @ state.loadings.T
    align_to_principal_axes(state)
    np.testing.assert_allclose(state.scores @ state.loadings.T, before, atol=1e-12)
    np.testing.assert_allclose(state.scores.T @ state.scores, 30 * np.eye(4), atol=1e-9)
    products = state.loadings.T @ state.loadings
    np.testing.assert_allclose(products, np.diag(np.diag(products)), atol=1e-9)


def test_surplus_components_are_removed_quickly():
    # Without the rotation this fit was still removing components after 3000.
    x, _ = _data(shape=(200, 40), missing=0.0, noise=0.05)
    model = FactorialVBPCA(9, random_state=0).fit(x)
    assert model.converged_
    assert model.effective_rank() == 3
    assert model.n_iter_ < 500


def test_a_growing_component_delays_stopping(monkeypatch):
    assert still_growing(np.array([1.0, 1e-9]), np.array([1.0, 1.1e-9]))
    assert not still_growing(np.array([1.0, 1e-9]), np.array([1.0005, 0.9e-9]))
    # Without components only the objective decides, two iterations after the
    # broad-prior phase at the earliest.
    model = FactorialVBPCA(0, niter_broadprior=5, tol=1e9).fit(_data()[0])
    assert model.converged_
    assert model.n_iter_ == 7
    monkeypatch.setattr(factorial, "still_growing", lambda *_: True)
    model = FactorialVBPCA(2, niter_broadprior=5, tol=1e9, maxiters=12)
    assert model.fit(_data()[0]).n_iter_ == 12
    assert not model.converged_


def test_predict_cells_matches_the_full_reconstruction():
    x, _ = _data()
    model = FactorialVBPCA(4, random_state=0).fit(x)
    rows, columns = (index.ravel() for index in np.indices(x.shape))
    value, variance = model.predict_cells(rows, columns, return_variance=True)
    full = model.inverse_transform(model.scores_)
    np.testing.assert_allclose(value.reshape(x.shape), full, atol=1e-12)
    s2 = model.scores_**2 + model.scores_variance_
    w2 = model.components_**2 + model.components_variance_
    expected = s2 @ w2 - model.scores_**2 @ model.components_**2 + model.mean_variance_
    np.testing.assert_allclose(variance.reshape(x.shape), expected, atol=1e-12)
    repeated = model.predict_cells([1, 1], [2, 2])
    np.testing.assert_allclose(repeated, full[[1, 1], 2], atol=1e-12)
    assert model.predict_cells([], []).shape == (0,)


@pytest.mark.parametrize(
    ("rows", "columns"),
    [
        ([0], [0, 1]),
        ([-1], [0]),
        ([60], [0]),
        ([0], [20]),
        ([0.5], [0]),
        ([[0]], [[0]]),
    ],
)
def test_predict_cells_rejects_invalid_coordinates(rows, columns):
    model = FactorialVBPCA(2, random_state=0, maxiters=30).fit(_data()[0])
    with pytest.raises(ValueError, match=r"rows|columns"):
        model.predict_cells(rows, columns)


def test_zero_components_and_no_mean():
    x, _ = _data(missing=0.0)
    x += 5.0
    empty = FactorialVBPCA(0, random_state=0).fit(x)
    assert empty.components_.shape == (0, 20)
    np.testing.assert_allclose(empty.mean_, x.mean(axis=0), rtol=0.02)
    assert empty.transform(x).shape == (60, 0)
    assert np.isfinite(empty.score(x))
    centered = FactorialVBPCA(3, bias=False, random_state=0).fit(x)
    np.testing.assert_array_equal(centered.mean_, 0.0)
    np.testing.assert_array_equal(centered.mean_variance_, 0.0)


@pytest.mark.parametrize("x", [np.full((6, 4), 3.0), np.zeros((6, 4))])
def test_constant_data(x):
    model = FactorialVBPCA(2, random_state=0).fit(x)
    np.testing.assert_allclose(model.inverse_transform(model.scores_), x, atol=0.05)
    assert np.isfinite(model.objective_).all()


@pytest.mark.parametrize(
    "option",
    [
        {"maxiters": 0},
        {"maxiters": 1.5},
        {"niter_broadprior": -1},
        {"tol": -1.0},
        {"tol": np.nan},
        {"hp_va": -1.0},
        {"va_init": 0.0},
        {"maxiters": np.inf},
        {"maxiters": None},
        {"num_cpu": 1.5},
        {"hp_va": 0.0, "hp_vb": 1.0},
        {"n_components": 21},
        {"n_components": -1},
    ],
    ids=str,
)
def test_invalid_parameters_are_rejected(option):
    with pytest.raises(ValueError, match=next(iter(option))):
        FactorialVBPCA(**option).fit(_data()[0])


def test_invalid_data_and_failed_refit_leave_no_fit():
    x, _ = _data()
    model = FactorialVBPCA(2, random_state=0, maxiters=30).fit(x)
    x[:, 0] = np.nan
    with pytest.raises(ValueError, match="unobserved training features"):
        model.fit(x)
    assert not hasattr(model, "n_features_in_")
    with pytest.raises(NotFittedError):
        model.transform(x)
    with pytest.raises(NotFittedError):
        model.predict_cells([0], [0])


def test_iteration_limit_is_reported():
    model = FactorialVBPCA(5, random_state=0, maxiters=25).fit(_data()[0])
    assert model.n_iter_ == 25
    assert not model.converged_


@pytest.mark.parametrize("sparse", [False, True])
def test_projection_budget_is_checked_before_solving(sparse, monkeypatch):
    x, _ = _data(shape=(12, 4), rank=2, missing=0.0)
    model = FactorialVBPCA(2, maxiters=4, random_state=0).fit(x)
    new = _sparse(x[:3]) if sparse else x[:3]
    expected = model.transform(new)
    model.max_dense_bytes = expected.nbytes
    np.testing.assert_array_equal(model.transform(new), expected)
    model.max_dense_bytes -= 1

    def forbidden(*args, **kwargs):
        pytest.fail("projection allocated or solved before checking the output budget")

    monkeypatch.setattr(factorial, "project", forbidden)
    with pytest.raises(
        ValueError, match=r"Conditional projection outputs.*max_dense_bytes"
    ):
        model.transform(new)


def test_rank_zero_projection_fits_a_zero_output_budget():
    x, _ = _data(shape=(12, 4), rank=2, missing=0.0)
    model = FactorialVBPCA(0, maxiters=4, random_state=0).fit(x)
    model.max_dense_bytes = 0
    assert model.transform(_sparse(x[:3])).shape == (3, 0)


def test_works_with_sklearn_tools():
    x, _ = _data(shape=(80, 12))
    pipeline = make_pipeline(
        MissingAwareStandardScaler(), FactorialVBPCA(random_state=0, maxiters=60)
    )
    search = GridSearchCV(pipeline, {"factorialvbpca__n_components": [1, 3]}, cv=3)
    search.fit(x)
    assert search.best_params_ == {"factorialvbpca__n_components": 3}
    model = clone(search.best_estimator_[-1]).fit(x)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.transform(x), model.transform(x))
    frame = model.set_output(transform="pandas").transform(x)
    assert list(frame.columns) == ["vbpca0", "vbpca1", "vbpca2"]


def test_passes_sklearn_estimator_checks():
    code = (
        "import os\n"
        "os.environ['SCIPY_ARRAY_API'] = '1'\n"
        "from sklearn.utils.estimator_checks import check_estimator\n"
        "from vbpca_py import FactorialVBPCA\n"
        "results = check_estimator(FactorialVBPCA(1, maxiters=200, random_state=0))\n"
        "assert results and all(r['status'] == 'passed' for r in results), "
        "[r for r in results if r['status'] != 'passed']\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
