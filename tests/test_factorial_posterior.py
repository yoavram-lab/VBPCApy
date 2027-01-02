"""Independent conditional Gaussian references and factorial fit provenance."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
import scipy.sparse as sp

from vbpca_py import FactorialVBPCA, ProjectionPosterior, factorial


def _fit(rank=2, **options):
    data = np.random.default_rng(7).normal(size=(20, 5))
    return FactorialVBPCA(rank, maxiters=8, random_state=4, **options).fit(data)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("rank", [0, 2])
def test_conditional_moments_match_independent_gaussian_system(sparse, rank):
    model = _fit(rank)
    x = np.array([[0.0, np.nan, 1.5, np.nan, -0.2], [np.nan] * 5])
    if sparse:
        rows, cols = np.nonzero(np.isfinite(x))
        values = sp.csr_array((x[rows, cols], (rows, cols)), shape=x.shape)
    else:
        values = x
    posterior = model.transform_posterior(values)
    assert isinstance(posterior, ProjectionPosterior)
    np.testing.assert_array_equal(posterior.mean, model.transform(values))
    for row in range(len(x)):
        observed = np.flatnonzero(np.isfinite(x[row]))
        weights = model.components_[:, observed].T
        uncertainty = np.diag(model.components_variance_[:, observed].sum(axis=1))
        precision = (
            np.eye(rank) + (weights.T @ weights + uncertainty) / model.noise_variance_
        )
        expected_covariance = np.linalg.inv(precision)
        target = (
            weights.T
            @ (x[row, observed] - model.mean_[observed])
            / model.noise_variance_
        )
        np.testing.assert_allclose(
            posterior.covariance[row], expected_covariance, atol=1e-12
        )
        np.testing.assert_allclose(
            posterior.mean[row], expected_covariance @ target, atol=1e-12
        )
    np.testing.assert_array_equal(posterior.covariance[1], np.eye(rank))


def test_conditional_covariance_retains_cross_terms_and_owned_arrays():
    model = _fit()
    model.components_ = np.array([[1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.5, 0.0, 0.0, 0.0]])
    model.components_variance_[:] = 0.1
    x = np.ones((2, 5))
    first = model.transform_posterior(x)
    second = model.transform_posterior(x)
    assert abs(first.covariance[0, 0, 1]) > 1e-3
    assert not np.shares_memory(first.mean, model.scores_)
    assert not np.shares_memory(first.covariance, model.scores_variance_)
    first.mean[:] = 9
    first.covariance[:] = 9
    np.testing.assert_array_equal(model.transform_posterior(x).mean, second.mean)
    np.testing.assert_array_equal(
        model.transform_posterior(x).covariance, second.covariance
    )


def test_explicit_mask_and_missing_row_have_the_same_posterior():
    model = _fit()
    values = np.arange(15.0).reshape(3, 5)
    mask = np.array([[True, False, True, False, True], [False] * 5, [True] * 5])
    with_mask = model.transform_posterior(values, mask=mask)
    with_nan = model.transform_posterior(np.where(mask, values, np.nan))
    np.testing.assert_array_equal(with_mask.mean, with_nan.mean)
    np.testing.assert_array_equal(with_mask.covariance, with_nan.covariance)


def test_posterior_budget_covers_means_and_covariances_before_solver(monkeypatch):
    model = _fit()
    x = sp.csr_array(np.ones((3, 5)))
    expected = model.transform_posterior(x)
    model.max_dense_bytes = expected.mean.nbytes + expected.covariance.nbytes
    np.testing.assert_array_equal(
        model.transform_posterior(x).covariance, expected.covariance
    )
    model.max_dense_bytes -= 1
    monkeypatch.setattr(
        factorial, "project", lambda *a, **k: pytest.fail("solver called")
    )
    with pytest.raises(ValueError, match="max_dense_bytes"):
        model.transform_posterior(x)


def test_fit_record_is_json_and_retains_initial_generator_state():
    rng = np.random.Generator(np.random.MT19937(8))
    before = rng.bit_generator.state
    x = np.random.default_rng(4).normal(size=(12, 5))
    model = FactorialVBPCA(2, maxiters=5, random_state=rng, num_cpu=1).fit(x)
    record = json.loads(json.dumps(model.settings_, allow_nan=False))
    assert record["schema_version"] == 1
    assert record["estimator"] == "FactorialVBPCA"
    assert record["data_scale"] == model.data_scale_
    assert record["n_observed"] == x.size
    assert record["n_iter"] == model.n_iter_
    assert record["convergence_reason"] == "maxiters"
    assert record["thread_policy"] == "explicit"
    np.testing.assert_array_equal(
        record["initial_random_state"]["state"]["key"], before["state"]["key"]
    )
    model.set_params(maxiters=99)
    assert record["parameters"]["maxiters"] == 5
    restored = pickle.loads(pickle.dumps(model))
    assert restored.settings_ == model.settings_
    np.testing.assert_array_equal(
        restored.transform_posterior(x).covariance,
        model.transform_posterior(x).covariance,
    )


def test_record_scale_matches_the_observed_centered_rms():
    x = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
    model = FactorialVBPCA(1, maxiters=4, random_state=0).fit(x)
    expected = np.sqrt(np.nanmean((x - np.nanmean(x, axis=0)) ** 2))
    assert model.data_scale_ == pytest.approx(expected)
    assert model.settings_["data_scale"] == model.data_scale_


def test_failed_refit_clears_the_record_and_termination_state():
    model = _fit()
    with pytest.raises(ValueError, match="no training observations"):
        model.fit(np.full((4, 5), np.nan))
    for name in (
        "settings_",
        "convergence_reason_",
        "data_scale_",
        "_initial_random_state_",
    ):
        assert not hasattr(model, name)
