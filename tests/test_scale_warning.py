"""Warn about data on a scale that the default priors do not suit."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from vbpca_py import (
    VBPCA,
    CVConfig,
    MissingAwareOneHotEncoder,
    MissingAwareStandardScaler,
    cross_validate_components,
    legacy,
    select_n_components,
)

FAST = {
    "maxiters": 5,
    "niter_broadprior": 2,
    "random_state": 0,
    "num_cpu": 1,
    "runtime_tuning": "off",
}


def _table(seed=0, shape=(80, 8)):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(shape[0], 2)) @ rng.normal(size=(2, shape[1]))
    x = MissingAwareStandardScaler().fit_transform(x + 0.5 * rng.normal(size=shape))
    x[rng.random(shape) < 0.1] = np.nan
    return x


def _sparse(x):
    rows, columns = np.nonzero(~np.isnan(x))
    return sp.csr_matrix((x[rows, columns], (rows, columns)), shape=x.shape)


@pytest.mark.parametrize("scale", [1e-3, 0.1, 300.0, 1e4])
@pytest.mark.parametrize("convert", [np.asarray, _sparse])
def test_badly_scaled_data_warn_once_at_the_caller(scale, convert):
    x = convert(scale * _table())
    with pytest.warns(UserWarning, match="overall standard deviation") as caught:
        VBPCA(2, **FAST).fit(x)
    scale_warnings = [w for w in caught if "standard deviation" in str(w.message)]
    assert len(scale_warnings) == 1
    assert scale_warnings[0].filename == __file__


@pytest.mark.parametrize("select", [select_n_components, cross_validate_components])
def test_selection_warns_once(select):
    extra = (
        {"config": CVConfig(n_splits=2)} if select is cross_validate_components else {}
    )
    with pytest.warns(UserWarning, match="overall standard deviation") as caught:
        select(1e3 * _table(), components=[1, 2], **extra, **FAST)
    scale_warnings = [w for w in caught if "standard deviation" in str(w.message)]
    assert len(scale_warnings) == 1


def _one_hot(levels):
    codes = np.random.default_rng(0).integers(0, levels, size=(200, 3)).astype(str)
    return MissingAwareOneHotEncoder(mean_center=True).fit_transform(codes)


@pytest.mark.parametrize(
    ("x", "options"),
    [
        (_table(), {}),
        (_sparse(_table()), {}),
        (50.0 * _table(), {}),
        (1e6 + _table(), {}),
        (_one_hot(2), {}),
        (_one_hot(10), {}),
        (np.full((10, 4), 7.0), {}),
        (np.full((1000, 4), 1e6 / 3), {}),
        (1e-3 * _table(), {"va_init": 1e-3}),
    ],
    ids=[
        "dense",
        "sparse",
        "x50",
        "offset",
        "binary",
        "levels",
        "constant",
        "large_constant",
        "va_init",
    ],
)
def test_suitable_data_do_not_warn(x, options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        VBPCA(2, **FAST, **options).fit(x)
        legacy.VBPCA(2, **FAST).fit(1e-3 * _table().T)
    assert not [w for w in caught if "standard deviation" in str(w.message)]


def test_uncentered_fit_counts_the_offset():
    x = 1e3 + _table()
    with pytest.warns(UserWarning, match="overall standard deviation of 1e"):
        VBPCA(2, bias=False, **FAST).fit(x)


@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_the_warning_marks_a_real_loss_of_accuracy(scale):
    # Simulated evidence for the range: the same data, rescaled.
    x = _table(shape=(100, 8))
    settings = {"random_state": 0, "num_cpu": 1, "runtime_tuning": "off"}
    reference = VBPCA(4, **settings).fit(x).reconstruction_
    with pytest.warns(UserWarning, match="overall standard deviation"):
        scaled = VBPCA(4, **settings).fit(scale * x).reconstruction_ / scale
    assert np.linalg.norm(scaled - reference) > 0.3 * np.linalg.norm(reference)
