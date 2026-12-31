"""Model covariance and precision agree with each other and with scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.exceptions import NotFittedError

from vbpca_py import VBPCA, FactorialVBPCA
from vbpca_py._base_estimator import LinearGaussianEstimator


def _data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 2)) @ rng.normal(size=(2, 6)) + 1.0
    return x + 0.4 * rng.normal(size=x.shape)


@pytest.mark.parametrize("cls", [VBPCA, FactorialVBPCA])
@pytest.mark.parametrize("rank", [0, 2, 5])
def test_covariance_matches_the_scored_density(cls, rank):
    x = _data()
    model = cls(rank, maxiters=60, niter_broadprior=10, random_state=0).fit(x)
    covariance = model.get_covariance()
    density = multivariate_normal(model.mean_, covariance).logpdf(x)
    np.testing.assert_allclose(density, model.score_samples(x), rtol=1e-9)
    np.testing.assert_allclose(
        model.get_precision(), np.linalg.inv(covariance), atol=1e-9
    )


@pytest.mark.parametrize("cls", [VBPCA, FactorialVBPCA])
@pytest.mark.parametrize("name", ["get_covariance", "get_precision"])
def test_fitting_and_memory_limits(cls, name):
    with pytest.raises(NotFittedError):
        getattr(cls(2), name)()
    model = cls(2, maxiters=30, niter_broadprior=5, random_state=0).fit(_data())
    model.max_dense_bytes = 100
    with pytest.raises(ValueError, match="max_dense_bytes"):
        getattr(model, name)()


def test_precision_is_accurate_with_little_noise():
    model = VBPCA(2, maxiters=30, niter_broadprior=5, random_state=0).fit(_data())
    basis = np.linalg.qr(np.random.default_rng(1).normal(size=(6, 6)))[0]
    model.components_ = np.array([[3.0], [2.0]]) * basis[:2]
    model.noise_variance_ = 1e-12
    exact = (basis[2:].T @ basis[2:]) / 1e-12
    np.testing.assert_allclose(model.get_precision(), exact, rtol=0, atol=1.0)


def test_reference_lists_the_shared_methods():
    page = Path(__file__).parents[1] / "docs" / "api" / "vbpca.md"
    if not page.is_file():
        pytest.skip("documentation sources are not available")
    shared = {
        name
        for name, value in vars(LinearGaussianEstimator).items()
        if callable(value) and not name.startswith("_")
    }
    for section in page.read_text(encoding="utf-8").split("::: vbpca_py.")[1:3]:
        listed = {
            line[10:] for line in section.splitlines() if line[:10] == " " * 8 + "- "
        }
        assert listed == shared
