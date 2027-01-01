"""Invalid scalar options raise instead of turning into another value."""

from __future__ import annotations

import numpy as np
import pytest

from vbpca_py import VBPCA, PCAOptions
from vbpca_py._option_values import BOOL_FIELDS, FLOAT_FIELDS, INT_FIELDS, OPTIONAL_INTS
from vbpca_py._pca_full import pca_full

BUILDERS = (PCAOptions, PCAOptions.from_kwargs)


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize(
    ("name", "value"),
    [
        *((name, "abc") for name in (*INT_FIELDS, *FLOAT_FIELDS, *OPTIONAL_INTS)),
        *((name, "maybe") for name in BOOL_FIELDS),
        *((name, np.nan) for name in FLOAT_FIELDS),
        *(
            ("earlystop", value)
            for value in (np.nan, "", [0], {"a": 1}, object, np.array([1, 0]))
        ),
        ("earlystop", np.array([])),
        *(
            (name, value)
            for name in ("maxiters", "hp_va", "earlystop")
            for value in (np.ma.masked, np.ma.array([3], mask=[True]))
        ),
        *((name, np.inf) for name in ("hp_va", "hp_vb", "hp_v", "va_init")),
        ("maxiters", np.inf),
        ("maxiters", -5),
        ("niter_broadprior", -1),
        ("maxiters", np.array([1, 2])),
        ("cfstop_rel", "x"),
        ("cfstop_curv", np.nan),
    ],
)
def test_invalid_scalar_names_the_option(build, name, value):
    with pytest.raises(ValueError, match=f"^{name} must be"):
        build(**{name: value})


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize(
    "value", [7, 7.0, "7", b"7", np.int64(7), np.array(7), np.array([[7.0]])]
)
def test_numeric_forms_used_by_legacy_callers_still_convert(build, value):
    options = build(maxiters=value, minangle=value)
    assert (options.maxiters, options.minangle) == (7, 7.0)
    assert type(options.maxiters) is int


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        *((v, True) for v in (True, 1, 1.0, "1", " True ", "on", "yes", np.True_)),
        *((v, False) for v in (False, 0, "0", "false", b"off", "no")),
        (np.array([[1]]), True),
        (np.array([[0]]), False),
    ],
)
def test_boolean_forms(build, value, expected):
    assert build(earlystop=value).earlystop is expected


@pytest.mark.parametrize("build", BUILDERS)
def test_none_keeps_its_documented_meaning(build):
    options = build(maxiters=None, minangle=None, hp_va=None, num_cpu=None)
    assert options.maxiters == 0
    assert options.minangle == float("inf")
    assert options.hp_va == pytest.approx(0.001)
    assert options.num_cpu is None
    assert PCAOptions(minangle=float("inf")).minangle == float("inf")


@pytest.mark.parametrize("build", BUILDERS)
def test_unknown_criterion_names_fail_on_both_paths(build):
    with pytest.raises(ValueError, match="convergence_criteria"):
        build(convergence_criteria={"typo": True})
    with pytest.raises(ValueError, match="criterion_order"):
        build(criterion_order=("typo",))


def test_criterion_order_accepts_any_iterable():
    names = ("rms_plateau", "angle")
    for order in (iter(names), list(names), np.array(names)):
        assert PCAOptions(criterion_order=order).criterion_order == names
    with pytest.raises(ValueError, match="criterion_order"):
        PCAOptions(criterion_order=("typo", 1))


def test_solver_and_estimator_report_the_same_error():
    x = np.random.default_rng(0).normal(size=(6, 5))
    with pytest.raises(ValueError, match=r"^maxiters must be"):
        pca_full(x, 1, maxiters="abc")
    with pytest.raises(ValueError, match=r"^maxiters must be"):
        VBPCA(1, maxiters="abc").fit(x)
