"""Log-ratios of compositions, and the rules for missing parts and zeros."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import check_estimators_nan_inf

from vbpca_py import VBPCA, MissingAwareLogRatioTransformer

NAN = np.nan
CENTRE = np.eye(5) - 0.2


def _parts(rows=40, parts=5, seed=0):
    return np.random.default_rng(seed).dirichlet(np.full(parts, 0.7), size=rows)


def _distances(values):
    return np.linalg.norm(values[:, None] - values[None], axis=-1)


def test_centred_log_ratios_follow_their_definition():
    x = _parts()
    z = MissingAwareLogRatioTransformer().fit_transform(x)
    geometric = np.prod(x, axis=1, keepdims=True) ** (1 / 5)
    np.testing.assert_allclose(z, np.log(x / geometric), atol=1e-12)
    np.testing.assert_allclose(z.sum(axis=1), 0.0, atol=1e-12)


def test_default_isometric_coordinates_follow_their_definition():
    x = _parts()
    z = MissingAwareLogRatioTransformer(method="ilr").fit_transform(x)
    assert z.shape == (40, 4)
    for k in range(1, 5):
        geometric = np.prod(x[:, :k], axis=1) ** (1 / k)
        expected = np.sqrt(k / (k + 1)) * np.log(geometric / x[:, k])
        np.testing.assert_allclose(z[:, k - 1], expected, atol=1e-12)


def test_distances_are_aitchison_distances():
    x = _parts(12)
    logs = np.log(x[:, :, None] / x[:, None, :])
    squared = ((logs[:, None] - logs[None]) ** 2).sum(axis=(-2, -1)) / (2 * 5)
    random = np.linalg.qr(np.random.default_rng(1).normal(size=(5, 5)))[0]
    centred = random - random.mean(axis=0)
    basis = np.linalg.svd(centred, full_matrices=False)[0][:, :4]
    for options in ({}, {"method": "ilr"}, {"method": "ilr", "basis": basis}):
        z = MissingAwareLogRatioTransformer(**options).fit_transform(x)
        np.testing.assert_allclose(_distances(z), np.sqrt(squared), atol=1e-10)


@pytest.mark.parametrize("method", ["clr", "ilr"])
def test_round_trip_and_common_factors(method):
    x = _parts()
    model = MissingAwareLogRatioTransformer(method=method)
    z = model.fit_transform(x)
    np.testing.assert_allclose(model.inverse_transform(z), x, atol=1e-14)
    factors = np.geomspace(1e-9, 1e9, 40)[:, None]
    np.testing.assert_allclose(model.transform(factors * x), z, atol=1e-10)


def test_inverse_accepts_values_that_do_not_sum_to_zero():
    model = MissingAwareLogRatioTransformer().fit(_parts())
    z = np.array([[1e4, 1e4, 0.0, 0.0, 0.0], [-800.0, -800.0, -800.0, -800.0, -900.0]])
    with np.errstate(all="raise", under="ignore"):
        x = model.inverse_transform(z)
    np.testing.assert_allclose(x[0], [0.5, 0.5, 0, 0, 0])
    np.testing.assert_allclose(x[1], [0.25] * 4 + [0], atol=1e-12)


def test_missing_parts_are_refused_by_default():
    x = _parts()
    for method in ("clr", "ilr"):
        model = MissingAwareLogRatioTransformer(method=method).fit(x)
        assert not get_tags(model).input_tags.allow_nan
        assert get_tags(model).input_tags.positive_only
        check_estimators_nan_inf(
            "ratio", clone(model).set_params(zero_replacement=0.01)
        )
        gap = x.copy()
        gap[3, 1] = NAN
        with pytest.raises(ValueError, match=r"Row 3 misses part 1.*propagate"):
            model.transform(gap)
        with pytest.raises(ValueError, match="Row 3 misses part 1"):
            model.transform(x, mask=~np.isnan(gap))
        with pytest.raises(ValueError, match="Row 3 misses part 1"):
            clone(model).fit(gap)


def test_gaps_propagate_to_the_values_that_use_them():
    x = _parts()
    gap = x.copy()
    gap[0, 4] = gap[1, 0] = gap[2, 2] = NAN
    gap[3] = NAN
    for method in ("clr", "ilr"):
        model = MissingAwareLogRatioTransformer(method=method, missing="propagate")
        assert get_tags(model).input_tags.allow_nan
        complete = model.fit_transform(x)
        z = model.fit_transform(gap)
        np.testing.assert_array_equal(z[4:], complete[4:])
        if method == "clr":
            assert np.isnan(z[:4]).all()
        else:
            known = [[1, 1, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
            np.testing.assert_array_equal(~np.isnan(z[:4]), np.array(known, bool))
            np.testing.assert_allclose(z[0, :3], complete[0, :3], atol=1e-12)
        masked = model.transform(np.where(np.isnan(gap), -5.0, gap), ~np.isnan(gap))
        np.testing.assert_array_equal(masked, z)
        back = model.inverse_transform(z)
        assert np.isnan(back[:4]).all()
        np.testing.assert_allclose(back[4:], x[4:], atol=1e-14)


def test_observed_parts_are_shifted_by_a_constant_of_the_row():
    x = _parts()
    gap = x.copy()
    gap[0, 4] = NAN
    gap[1, 1:] = NAN
    model = MissingAwareLogRatioTransformer(missing="observed")
    complete, z = model.fit_transform(x), model.fit_transform(gap)
    shift = z[0, :4] - complete[0, :4]
    np.testing.assert_allclose(shift, shift[0], atol=1e-12)
    assert abs(shift[0]) > 0.01
    np.testing.assert_allclose(z[0, :4].sum(), 0.0, atol=1e-12)
    assert np.isnan(z[0, 4])
    # One part has no ratio.
    assert np.isnan(z[1]).all()
    back = model.inverse_transform(z)
    np.testing.assert_allclose(back[0, :4], x[0, :4] / x[0, :4].sum(), atol=1e-14)
    assert np.isnan(back[0, 4])
    assert np.isnan(back[1]).all()
    np.testing.assert_allclose(back[2:], x[2:], atol=1e-14)


def test_a_sparse_basis_limits_the_effect_of_a_gap():
    # Two pairs, and the contrast between them, with rounding errors.
    basis = np.array([[1, 0, 0.5], [-1, 0, 0.5], [0, 1, -0.5], [0, -1, -0.5]], float)
    basis[:, :2] /= np.sqrt(2)
    basis[0, 1] = 1e-17
    model = MissingAwareLogRatioTransformer(
        method="ilr", missing="propagate", basis=basis
    )
    z = model.fit_transform([[0.1, 0.2, 0.3, 0.4], [NAN, 0.2, 0.3, 0.4]])
    np.testing.assert_array_equal(np.isnan(z[1]), [True, False, True])
    assert z[1, 1] == pytest.approx(np.log(0.3 / 0.4) / np.sqrt(2))
    assert basis[0, 1] > 0  # The given array is not changed.


def test_zeros_need_an_explicit_value():
    x = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    with pytest.raises(ValueError, match="Part 2 of row 0 is zero"):
        MissingAwareLogRatioTransformer().fit(x)
    model = MissingAwareLogRatioTransformer(zero_replacement=0.01)
    replaced = np.where(x == 0, 0.01, x)
    np.testing.assert_allclose(
        model.fit_transform(x),
        MissingAwareLogRatioTransformer().fit_transform(replaced),
        atol=1e-12,
    )
    assert x[0, 2] == 0
    # A masked zero is a missing part, and not a zero.
    gap = MissingAwareLogRatioTransformer(missing="observed")
    assert np.isnan(gap.fit_transform(x, mask=x > 0)[0, 2])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"method": "alr"}, "method must be"),
        ({"missing": "drop"}, "missing must be"),
        ({"method": "ilr", "missing": "observed"}, "requires method='clr'"),
        ({"basis": np.eye(5)[:, :4]}, "requires method='ilr'"),
        ({"method": "ilr", "basis": np.eye(5)}, "must have shape"),
        ({"method": "ilr", "basis": np.eye(5)[:, :4]}, "sum to zero"),
        ({"method": "ilr", "basis": np.zeros((5, 4))}, "orthonormal"),
        (
            {"method": "ilr", "basis": 1.000001 * np.linalg.svd(CENTRE)[0][:, :4]},
            "orthonormal",
        ),
        ({"zero_replacement": 0.0}, "positive number"),
        ({"zero_replacement": NAN}, "positive number"),
        ({"zero_replacement": np.inf}, "positive number"),
        ({"zero_replacement": "small"}, "positive number"),
    ],
)
def test_invalid_options_are_refused_during_fit(options, message):
    model = MissingAwareLogRatioTransformer(**options)
    with pytest.raises(ValueError, match=message):
        model.fit(_parts())
    with pytest.raises(NotFittedError):
        model.transform(_parts())


def test_invalid_parts_are_refused():
    model = MissingAwareLogRatioTransformer(zero_replacement=0.1)
    with pytest.raises(ValueError, match="must be positive"):
        model.fit([[0.5, -0.1], [0.5, 0.5]])
    with pytest.raises(ValueError, match="two parts"):
        model.fit([[0.5], [0.5]])
    with pytest.raises(ValueError, match="infinity"):
        model.fit([[0.5, np.inf], [0.5, 0.5]])


def test_parameters_changed_after_fit_are_checked():
    x = _parts()
    gap = x.copy()
    gap[0, 1] = NAN
    for before, after, message in (
        ({}, {"missing": "bogus"}, "missing must be"),
        ({"method": "ilr"}, {"missing": "observed"}, "requires method='clr'"),
        ({}, {"zero_replacement": -1}, "positive number"),
        ({}, {"method": "ilr"}, "call fit again"),
        ({"method": "ilr"}, {"method": "clr"}, "call fit again"),
    ):
        model = MissingAwareLogRatioTransformer(**before).fit(x)
        z = model.transform(x)
        model.set_params(**after)
        with pytest.raises(ValueError, match=message):
            model.transform(gap)
        with pytest.raises(ValueError, match=message):
            model.inverse_transform(z)


def test_the_inverse_uses_its_mask():
    x = _parts()
    for options in ({"missing": "observed"}, {"method": "ilr"}):
        model = MissingAwareLogRatioTransformer(**options)
        z = model.fit_transform(x)
        mask = np.ones(z.shape, dtype=bool)
        mask[0, 1] = mask[1, 1:] = False
        back = model.inverse_transform(z, mask)
        gaps = np.where(mask, z, NAN)
        np.testing.assert_array_equal(back, model.inverse_transform(gaps))
        np.testing.assert_allclose(back[2:], x[2:], atol=1e-14)
        # One observed ratio says nothing about the parts.
        assert np.isnan(back[1]).all()
        assert np.isnan(back[0]).sum() == (1 if z.shape == x.shape else 5)


def test_names_and_pipeline():
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame(_parts(30, 3), columns=["sand", "silt", "clay"])
    for method, names in (("clr", list(table)), ("ilr", ["ilr0", "ilr1"])):
        model = MissingAwareLogRatioTransformer(method=method)
        frame = model.set_output(transform="pandas").fit_transform(table)
        assert list(frame.columns) == names
    table.iloc[4, 2] = NAN
    pipe = Pipeline([
        ("ratio", MissingAwareLogRatioTransformer(method="ilr", missing="propagate")),
        ("pca", VBPCA(1, maxiters=5, num_cpu=1, runtime_tuning="off", verbose=0)),
    ])
    assert np.isfinite(pipe.fit_transform(table)).all()
