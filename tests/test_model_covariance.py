"""Model covariance and precision agree with each other and with scoring."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.exceptions import NotFittedError

from vbpca_py import VBPCA, FactorialVBPCA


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
