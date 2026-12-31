"""Warn about data on a scale that the default priors do not suit."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.pipeline import make_pipeline

import vbpca_py
from vbpca_py import (
    VBPCA,
    CVConfig,
    MissingAwareOneHotEncoder,
    MissingAwareStandardScaler,
    cross_validate_components,
    legacy,
    recommend_config,
    select_n_components,
)
from vbpca_py._validation import _overall_spread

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


def _assert_one_warning_here(caught):
    found = [w for w in caught if "standard deviation" in str(w.message)]
    assert len(found) == 1
    assert found[0].filename == __file__


def _sparse(x):
    rows, columns = np.nonzero(~np.isnan(x))
    return sp.csr_matrix((x[rows, columns], (rows, columns)), shape=x.shape)


@pytest.mark.parametrize("scale", [1e-3, 0.02, 300.0, 1e4])
@pytest.mark.parametrize("convert", [np.asarray, _sparse])
def test_badly_scaled_data_warn_once_at_the_caller(scale, convert):
    x = convert(scale * _table())
    with pytest.warns(UserWarning, match="overall standard deviation") as caught:
        VBPCA(2, **FAST).fit(x)
    _assert_one_warning_here(caught)
    with pytest.warns(UserWarning, match="overall standard deviation") as caught:
        VBPCA(2, **FAST).fit_transform(x)
    _assert_one_warning_here(caught)


@pytest.mark.parametrize("select", [select_n_components, cross_validate_components])
def test_selection_warns_once(select):
    extra = (
        {"config": CVConfig(n_splits=2)} if select is cross_validate_components else {}
    )
    with pytest.warns(UserWarning, match="overall standard deviation") as caught:
        select(1e3 * _table(), components=[1, 2], **extra, **FAST)
    _assert_one_warning_here(caught)


def test_pipelines_report_the_caller():
    with pytest.warns(UserWarning, match="overall standard deviation") as caught:
        make_pipeline(VBPCA(2, **FAST)).fit(1e3 * _table())
    _assert_one_warning_here(caught)


def test_a_folder_named_like_the_package_is_user_code():
    folder = Path(vbpca_py.__file__).parent
    script = f"{folder}_analysis{os.sep}user.py"
    code = compile("model.fit(x)", script, "exec")
    with pytest.warns(UserWarning, match="overall standard deviation") as caught:
        exec(code, {"model": VBPCA(2, **FAST), "x": 1e3 * _table()})  # noqa: S102 - fixed code with a chosen file name
    found = [w for w in caught if "standard deviation" in str(w.message)]
    assert found[0].filename == script


def test_library_presets_do_not_hide_the_warning():
    x = 0.01 * _table()
    settings = {**recommend_config(n=80, p=8), **FAST}
    with pytest.warns(UserWarning, match="overall standard deviation"):
        VBPCA(2, **settings).fit(x)


def test_invalid_capacities_are_reported_first():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="n_components"):
            select_n_components(1e3 * _table(), components=[99], **FAST)


def _one_hot(levels):
    codes = np.random.default_rng(0).integers(0, levels, size=(2000, 3)).astype(str)
    return MissingAwareOneHotEncoder(mean_center=True).fit_transform(codes)


@pytest.mark.parametrize(
    ("x", "options"),
    [
        (_table(), {}),
        (_sparse(_table()), {}),
        (50.0 * _table(), {}),
        (1e6 + _table(), {}),
        (_one_hot(2), {}),
        (_one_hot(100), {}),
        (_table().astype(np.float32), {}),
        (sp.csr_array(_sparse(_table())), {}),
        (np.full((10, 4), 7.0), {}),
        (np.full((1000, 4), 1e6 / 3), {}),
    ],
    ids=[
        "dense",
        "sparse",
        "x50",
        "offset",
        "binary",
        "levels",
        "float32",
        "sparse_array",
        "constant",
        "large_constant",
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


@pytest.mark.parametrize("bias", [True, False])
def test_spread_matches_numpy(bias):
    x = 5.0 + _table(shape=(300, 7)) * np.arange(1, 8)
    center = np.nanmean(x, axis=0) if bias else 0.0
    expected = np.sqrt(np.nanmean((x - center) ** 2))
    for data in (x, _sparse(x)):
        assert _overall_spread(data, bias=bias) == pytest.approx(expected, rel=1e-12)


def test_a_huge_constant_column_does_not_hide_the_others():
    x = np.column_stack([np.full(80, 1e13), 1e-3 * _table()])
    assert _overall_spread(x, bias=True) == pytest.approx(1e-3, rel=0.2)
