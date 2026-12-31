"""The angle criterion must not stop a fit whose components still change (#331)."""

from __future__ import annotations

import numpy as np
import pytest

from vbpca_py import VBPCA, legacy
from vbpca_py._converge import _loading_change
from vbpca_py._pca_full import _build_options

_SERIAL = {"num_cpu": 1, "runtime_tuning": "off"}
_NO_STOPPING = dict.fromkeys(
    ["angle", "earlystop", "rms_plateau", "cost", "composite", "slowing_down"], False
)


def _low_rank(seed: int, missing: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(100, 2)) @ rng.normal(size=(2, 8))
    x += 0.5 * rng.normal(size=x.shape)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    x[rng.random(x.shape) < missing] = np.nan
    return x


def _one_hot(seed: int) -> np.ndarray:
    codes = np.random.default_rng(seed).integers(0, 3, size=(150, 5))
    return (codes[:, :, None] == np.arange(3)).reshape(150, -1).astype(float)


def _relative_error(model: VBPCA, reference: VBPCA) -> float:
    signal = np.linalg.norm(reference.reconstruction_ - reference.mean_)
    difference = np.linalg.norm(model.reconstruction_ - reference.reconstruction_)
    return float(difference / signal)


@pytest.mark.parametrize(
    ("x", "n_components", "options"),
    [
        (_low_rank(0), 8, {}),
        (_low_rank(0, missing=0.15), 8, {}),
        (_one_hot(0), 12, {}),
        (_one_hot(0), 12, {"niter_broadprior": 0, "minangle": 1e-4, "patience": 2}),
    ],
    ids=["complete", "missing", "one-hot", "one-hot-no-warmup"],
)
def test_modern_fit_matches_long_reference(x, n_components, options):
    common = {"random_state": 0, **options, **_SERIAL}
    model = VBPCA(n_components, **common).fit(x)
    reference = VBPCA(
        n_components, maxiters=600, convergence_criteria=_NO_STOPPING, **common
    ).fit(x)
    assert model.converged_
    assert model.n_iter_ < reference.n_iter_
    assert _relative_error(model, reference) < 1e-6
    assert model.noise_variance_ == pytest.approx(reference.noise_variance_, rel=1e-5)
    assert model.effective_rank() == reference.effective_rank()


def test_subspace_rule_restores_the_earlier_stop():
    # With as many components as features the angle is always zero, so the
    # angle alone stops at the first iteration after the broad-prior warm-up.
    x = _low_rank(0)
    fits = {
        rule: VBPCA(8, angle_rule=rule, random_state=0, **_SERIAL).fit(x)
        for rule in ("subspace", "stable")
    }
    assert fits["subspace"].n_iter_ == 101
    assert fits["subspace"].convergence_reason_ == "angle"
    assert fits["stable"].n_iter_ > 101
    assert _relative_error(fits["subspace"], fits["stable"]) > 0.01


def test_strict_legacy_uses_the_angle_alone_by_default():
    x = _low_rank(0).T
    default = legacy.VBPCA(8, random_state=0, **_SERIAL).fit(x)
    explicit = legacy.VBPCA(8, random_state=0, angle_rule="subspace", **_SERIAL).fit(x)
    assert default.n_iter_ == explicit.n_iter_
    np.testing.assert_array_equal(default.components_, explicit.components_)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, "subspace"),
        ({"compat_mode": "strict_legacy"}, "subspace"),
        ({"compat_mode": "modern"}, "stable"),
        ({"compat_mode": "modern", "angle_rule": "Subspace "}, "subspace"),
        ({"compat_mode": "strict_legacy", "angle_rule": "stable"}, "stable"),
    ],
)
def test_angle_rule_resolution(options, expected):
    assert _build_options(options)["angle_rule"] == expected


def test_unknown_angle_rule_is_rejected():
    with pytest.raises(ValueError, match="angle_rule must be one of"):
        _build_options({"angle_rule": "loose"})


def test_private_state_is_not_returned():
    model = VBPCA(3, random_state=0, **_SERIAL).fit(_low_rank(1))
    assert "_previous_noise_variance" not in model.learning_curve_


@pytest.mark.parametrize("n_features", [4, 60])
def test_loading_change_is_accurate_and_rotation_invariant(n_features):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(n_features, 3))
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    assert _loading_change(a @ rotation, a) < 1e-14
    scaled = a * (1.0 + 5e-11)
    assert _loading_change(scaled, a) == pytest.approx(1e-10, rel=1e-3)
    assert _loading_change(2.0 * a, a) == pytest.approx(0.75)


def test_loading_change_with_empty_loadings():
    empty, one = np.zeros((5, 0)), np.ones((5, 1))
    assert _loading_change(empty, empty) == pytest.approx(0.0)
    assert _loading_change(empty, one) == float("inf")
    assert _loading_change(one, empty) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(3))
def test_fit_whose_signal_collapses_still_stops(seed):
    # On this unstandardized scale every component is pruned. The vanishing
    # loadings keep a large relative change, which must not block the stop.
    model = VBPCA(5, random_state=0, **_SERIAL).fit(1500.0 * _low_rank(seed))
    assert model.converged_
    assert model.n_iter_ < 200
    assert np.linalg.norm(model.components_) ** 2 < 1e-8 * model.noise_variance_


@pytest.mark.parametrize(
    ("shape", "n_components", "seed"),
    [((80, 10), 4, 1), ((150, 6), 6, 0), ((150, 6), 6, 1), ((150, 6), 6, 2)],
    ids=["regrowing", "full-0", "full-1", "full-2"],
)
def test_signal_recovering_from_near_zero_is_not_cut_off(shape, n_components, seed):
    # Without a warm-up, small-scale loadings first shrink almost to zero while
    # the noise variance falls, then grow back. Neither phase is a collapsed fit.
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(shape[0], 2)) @ rng.normal(size=(2, shape[1]))
    x = 0.002 * (x + 0.3 * rng.normal(size=x.shape))
    common = {"niter_broadprior": 0, "random_state": 0, **_SERIAL}
    model = VBPCA(n_components, **common).fit(x)
    reference = VBPCA(
        n_components, maxiters=600, convergence_criteria=_NO_STOPPING, **common
    ).fit(x)
    assert model.effective_rank() == reference.effective_rank() > 0
    assert _relative_error(model, reference) < 1e-5


def test_nonfinite_loadings_never_count_as_settled():
    finite = np.ones((4, 2))
    for bad in (np.nan, np.inf):
        assert _loading_change(np.full((4, 2), bad), finite) == np.inf
        assert _loading_change(finite, np.full((4, 2), bad)) == np.inf
