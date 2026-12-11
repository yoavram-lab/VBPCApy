"""Failure controls for the uncertainty tutorial's numerical endpoint."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]


def _module():
    return runpy.run_path(str(ROOT / "scripts/gallery_uncertainty.py"))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_endpoint_change_is_refused(value):
    relative = _module()["_relative_change"]
    with pytest.raises(RuntimeError, match="undefined/nonfinite"):
        relative(np.array([value]), np.ones(1))
    with pytest.raises(RuntimeError, match="undefined/nonfinite"):
        relative(np.ones(1), np.array([value]))


@pytest.mark.parametrize(
    "field", ["reconstruction_", "variance_", "predictive_variance_"]
)
def test_every_nonfinite_diagnostic_is_refused(field):
    diagnostics = _module()["_diagnostics"]
    fit = SimpleNamespace(
        reconstruction_=np.ones((2, 2)),
        variance_=np.ones((2, 2)),
        predictive_variance_=np.ones((2, 2)),
        noise_variance_=0.1,
    )
    getattr(fit, field)[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="must be finite"):
        diagnostics(fit)


def test_failed_stopping_retains_both_fit_endpoints(tmp_path, monkeypatch):
    module = _module()
    run = module["run_example"]
    fit = SimpleNamespace(
        reconstruction_=np.ones((80, 6)),
        variance_=np.ones((80, 6)),
        predictive_variance_=np.full((80, 6), 1.1),
        noise_variance_=0.1,
        scores_=np.zeros((80, 2)),
        components_=np.zeros((2, 6)),
        mean_=np.zeros(6),
        n_iter_=2000,
        converged_=False,
        convergence_reason="maxiters",
    )
    fit.convergence_reason_ = "maxiters"

    class FakeFit:
        def __init__(self, **_options):
            pass

        def fit(self, _training):
            return fit

    monkeypatch.setitem(run.__globals__, "VBPCA", FakeFit)
    with pytest.raises(RuntimeError, match="stopping criterion was not met"):
        run(tmp_path)
    for filename in ["inputs.npz", "primary-fit.npz", "reference-fit.npz"]:
        assert (tmp_path / filename).is_file()
    assert (tmp_path / "primary-fit.json").is_file()
    with np.load(tmp_path / "primary-fit.npz") as retained:
        np.testing.assert_array_equal(retained["reconstruction_"], fit.reconstruction_)
