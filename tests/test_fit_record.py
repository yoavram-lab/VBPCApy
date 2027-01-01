"""Starting values and recorded settings of a fit."""

from __future__ import annotations

import json
from importlib.metadata import version

import numpy as np
import pytest
import scipy.sparse as sp

from vbpca_py import DEFAULT_CRITERION_ORDER, VBPCA, StartingValues
from vbpca_py._remove_empty import RandomStart, _slice_sample_initialization
from vbpca_py.legacy import pca_full

FITTED = ("components_", "scores_", "mean_", "noise_variance_", "prior_variances_")


def _table(kind: str) -> np.ndarray | sp.csr_array:
    rng = np.random.default_rng(5)
    data = rng.normal(size=(40, 2)) @ rng.normal(size=(2, 7))
    data += 0.3 * rng.normal(size=data.shape)
    if kind == "complete":
        return data
    data[rng.random(data.shape) < 0.2] = np.nan
    if kind == "missing":
        return data
    data[4] = np.nan  # The solver leaves out a row without observations.
    if kind == "empty row":
        return data
    return sp.csr_array(np.nan_to_num(data))


@pytest.mark.parametrize("kind", ["complete", "missing", "empty row", "sparse"])
@pytest.mark.parametrize("options", [{}, {"algorithm": "ppca"}, {"bias": False}])
def test_fit_from_starting_values_is_the_same_fit(
    kind: str, options: dict[str, object]
) -> None:
    """Also if the prior variances start to change during the fit."""
    data = _table(kind)
    settings = {
        "maxiters": 60,
        "niter_broadprior": 20,
        "runtime_tuning": "off",
        "num_cpu": 1,
        "verbose": 0,
        **options,
    }
    seeded = VBPCA(3, random_state=8, **settings)
    start = seeded.starting_values(data)
    assert not hasattr(seeded, "n_features_in_")
    assert isinstance(start, StartingValues)
    assert start["A"].shape == (7, 3)
    assert start["S"].shape == (3, 40)
    seeded.fit(data)
    repeated = VBPCA(3, init=start, **settings).fit(data)
    for name in FITTED:
        np.testing.assert_array_equal(getattr(repeated, name), getattr(seeded, name))
    assert repeated.n_iter_ == seeded.n_iter_
    assert repeated.settings_["niter_broadprior"] == 20


def test_starting_values_with_a_drawn_probe() -> None:
    """The probe is drawn from the same seed as in the fit."""
    data = _table("missing")
    settings = {"maxiters": 40, "niter_broadprior": 10, "verbose": 0, "num_cpu": 1}
    model = VBPCA(2, random_state=3, xprobe_fraction=0.1, **settings)
    start = model.starting_values(data)
    repeated = model.fit(data).components_
    model.set_params(init=start)
    np.testing.assert_array_equal(model.fit(data).components_, repeated)


def test_other_mappings_keep_the_prior_fixed() -> None:
    """The rule for starting values from elsewhere has not changed."""
    data = _table("complete")
    start = VBPCA(2, random_state=3).starting_values(data)
    options = {"maxiters": 30, "niter_broadprior": 5, "verbose": 0}
    model = VBPCA(2, init=dict(start), **options).fit(data)
    assert model.settings_["niter_broadprior"] == 31
    np.testing.assert_array_equal(model.prior_variances_, 1000.0)


def test_starting_values_need_a_random_start() -> None:
    """They would not be the values of the fit."""
    data = _table("complete")
    start = VBPCA(2, random_state=3).starting_values(data)
    with pytest.raises(ValueError, match="already has starting values"):
        VBPCA(2, init=start).starting_values(data)


def test_settings_are_resolved_and_plain() -> None:
    """Nothing is left at None or auto that the fit has decided."""
    data = _table("missing")
    model = VBPCA(
        2,
        maxiters=30,
        niter_broadprior=5,
        random_state=np.int64(3),
        convergence_criteria={"angle": False},
        minangle=np.inf,
        verbose=0,
    ).fit(data)
    settings = model.settings_
    assert json.loads(json.dumps(settings, allow_nan=False)) == settings
    assert settings["vbpca_py"] == version("vbpca_py")
    assert (settings["n_components"], settings["random_state"]) == (2, 3)
    assert settings["init"] == "random"
    assert settings["minangle"] == "inf"
    assert settings["criterion_order"] == list(DEFAULT_CRITERION_ORDER)
    assert settings["convergence_criteria"]["angle"] is False
    assert settings["convergence_criteria"]["rms_plateau"] is True
    assert settings["dense_sufficient_statistics"] == {
        "scores": "observed",
        "loadings": "observed",
    }
    for name in ("cov_writeback_mode", "accessor_mode", "angle_rule"):
        assert settings[name] not in {None, "auto"}
    assert settings["threads"]["score_update_dense"] >= 1


def test_criteria_outside_a_given_order_are_off() -> None:
    """The fit ignores criteria that ``criterion_order`` does not name."""
    result = pca_full(
        _table("complete").T,
        2,
        maxiters=3,
        niter_broadprior=0,
        criterion_order=["angle"],
    )
    enabled = result["Settings"]["convergence_criteria"]
    assert [name for name, on in enabled.items() if on] == ["angle"]


def test_settings_record_the_mask_and_the_probe() -> None:
    """Both change which cells are fitted."""
    data = _table("complete")
    options = {"maxiters": 5, "niter_broadprior": 1, "verbose": 0}
    plain = VBPCA(2, **options).fit(data).settings_
    masked = VBPCA(2, **options).fit(data, mask=data < data.max()).settings_
    probed = VBPCA(2, xprobe_fraction=0.1, **options).fit(data).settings_
    names = ("mask", "xprobe", "xprobe_fraction")
    assert [plain[name] for name in names] == [False, False, 0.0]
    assert [masked[name] for name in names] == [True, False, 0.0]
    assert [probed[name] for name in names] == [False, True, 0.1]


def test_settings_have_no_unused_thread_count() -> None:
    """The global number is recorded only if it was requested."""
    data = _table("complete")
    options = {"maxiters": 5, "niter_broadprior": 1, "verbose": 0}
    assert VBPCA(2, **options).fit(data).settings_["num_cpu"] is None
    assert VBPCA(2, num_cpu=2, **options).fit(data).settings_["num_cpu"] == 2


@pytest.mark.parametrize(
    ("columns", "statistics"), [(30, "observed"), (150, "complement")]
)
def test_settings_resolve_the_noise_statistics(columns: int, statistics: str) -> None:
    """The automatic choice depends on the size of the table."""
    rng = np.random.default_rng(5)
    data = rng.normal(size=(60, columns))
    data[rng.random(data.shape) < 0.05] = np.nan
    model = VBPCA(8, maxiters=5, niter_broadprior=1, verbose=0).fit(data)
    assert model.settings_["noise_sufficient_statistics"] == statistics


def test_other_mappings_keep_their_memory_layout() -> None:
    """Only ``StartingValues`` have their layout kept if samples are removed."""
    scores = np.arange(8.0).reshape(2, 4)
    kept = np.array([0, 2, 3])
    for init, order in (({"S": scores}, "F"), (RandomStart(S=scores), "C")):
        _slice_sample_initialization(init, kept, 4)
        result = np.asarray(init["S"])
        np.testing.assert_array_equal(result, scores[:, kept])
        assert result.flags[f"{order}_CONTIGUOUS"]
