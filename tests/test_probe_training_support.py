"""Independent support and retained-count controls for automatic probes."""

import numpy as np
import pytest
import scipy.sparse as sp

from vbpca_py import SelectionConfig, make_xprobe_mask, select_n_components


def coordinates(x):
    if sp.issparse(x):
        coo = x.tocoo()
        return {
            (int(r), int(c))
            for r, c, v in zip(coo.row, coo.col, coo.data, strict=True)
            if not np.isnan(v)
        }
    return set(zip(*np.nonzero(~np.isnan(x)), strict=True))


@pytest.mark.parametrize("sparse", [False, True])
def test_preserves_both_axes_and_caps_requested_count(sparse):
    # Four-edge cycle plus a singleton: minimum edge cover has three edges.
    x = np.array([[0.0, 2.0, np.nan], [3.0, 4.0, np.nan], [np.nan, np.nan, 0.0]])
    if sparse:
        rows, cols = np.nonzero(~np.isnan(x))
        x = sp.csr_matrix((x[rows, cols], (rows, cols)), shape=x.shape)
    original = coordinates(x)
    for seed in range(8):
        train, probe = make_xprobe_mask(
            x, 0.9, np.random.default_rng(seed), preserve_training_support=True
        )
        a, b = coordinates(train), coordinates(probe)
        assert len(b) == 2  # five observations minus the minimum three-edge cover
        assert a.isdisjoint(b)
        assert a | b == original
        assert {r for r, _ in a} == {0, 1, 2}
        assert {c for _, c in a} == {0, 1, 2}
        assert (2, 2) in a  # indispensable observed zero never held out
    assert coordinates(x) == original


def test_mask_declared_implicit_zeros_remain_training_support():
    x = sp.csr_matrix((2, 2), dtype=float)
    mask = sp.csr_matrix(np.ones((2, 2), dtype=bool))
    train, probe = make_xprobe_mask(
        x, 0.9, np.random.default_rng(3), mask=mask, preserve_training_support=True
    )
    assert len(coordinates(train)) == len(coordinates(probe)) == 2
    assert coordinates(train) | coordinates(probe) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert all(v == 0 for v in train.data)
    assert all(v == 0 for v in probe.data)


@pytest.mark.parametrize("sparse", [False, True])
def test_impossible_probe_is_explicit_and_empty_axes_stay_empty(sparse):
    x = np.array([[1.0, np.nan], [np.nan, 2.0]])
    if sparse:
        x = sp.diags([1.0, 2.0], format="csr")
    with pytest.raises(ValueError, match="no probe entries"):
        make_xprobe_mask(x, 0.5, preserve_training_support=True)
    y = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, np.nan], [np.nan] * 3])
    train, probe = make_xprobe_mask(
        y, 0.2, np.random.default_rng(1), preserve_training_support=True
    )
    assert np.isnan(train[2]).all()
    assert np.isnan(train[:, 2]).all()
    assert len(coordinates(probe)) == 1


@pytest.mark.parametrize("sparse", [False, True])
def test_default_sampling_remains_the_original_seeded_choice(sparse):
    x = np.arange(12.0, dtype=float).reshape(3, 4)
    if sparse:
        rows, cols = np.indices(x.shape)
        x = sp.csr_matrix((x.ravel(), (rows.ravel(), cols.ravel())), shape=x.shape)
    _, probe = make_xprobe_mask(x, 0.4, np.random.default_rng(29))
    choice = np.random.default_rng(29).choice(12, size=5, replace=False)
    assert coordinates(probe) == {(int(i // 4), int(i % 4)) for i in choice}


def test_native_selection_reproducer_and_trace():
    x = np.full((6, 5), np.nan)
    x[0, :] = 1.0
    x[1:, 0] = np.arange(5.0)
    x[1:, 1] = 2 * np.arange(5.0)
    kwargs = {
        "components": range(2),
        "config": SelectionConfig(
            metric="prms", patience=None, compute_explained_variance=False
        ),
        "xprobe_fraction": 0.5,
        "random_state": 1,
        "maxiters": 5,
        "niter_broadprior": 0,
    }
    with pytest.raises(ValueError, match="training observation"):
        select_n_components(x, **kwargs)
    _, _, trace, _ = select_n_components(x, preserve_training_support=True, **kwargs)
    assert len(trace) == 2
    for row in trace:
        assert row["probe_preserve_training_support"] is True
        assert row["requested_probe_fraction"] == pytest.approx(0.5)
        assert row["probe_eligible_count"] == 15
        assert (
            row["probe_count"] == 7
        )  # 6+5 vertices minus a maximum matching of size three
        assert row["realized_probe_fraction"] == pytest.approx(7 / 15)
        assert np.isfinite(row["prms"])


def test_opt_in_validation():
    with pytest.raises(TypeError, match="boolean"):
        make_xprobe_mask(np.ones((2, 2)), preserve_training_support="yes")
    with pytest.raises(ValueError, match="modern"):
        make_xprobe_mask(
            sp.eye(2), preserve_training_support=True, compat_mode="strict_legacy"
        )
    with pytest.raises(ValueError, match="automatic"):
        select_n_components(
            np.ones((2, 2)), preserve_training_support=True, xprobe=np.ones((2, 2))
        )


@pytest.mark.parametrize("fraction", [-0.1, np.nan, np.inf, 0.0, 1.0])
def test_invalid_opt_in_request_rejected_before_fitting(fraction):
    from vbpca_py.legacy import select_n_components as legacy_select

    for select in [select_n_components, legacy_select]:
        with pytest.raises(ValueError, match="automatic"):
            select(
                np.ones((3, 3)),
                components=[0],
                config=SelectionConfig(metric="rms"),
                preserve_training_support=True,
                xprobe_fraction=fraction,
            )


def test_prms_zero_fraction_uses_documented_default():
    _, _, trace, _ = select_n_components(
        np.ones((3, 3)),
        components=[0],
        config=SelectionConfig(metric="prms", compute_explained_variance=False),
        preserve_training_support=True,
        xprobe_fraction=0.0,
        random_state=7,
    )
    assert trace[0]["requested_probe_fraction"] == pytest.approx(0.1)
    assert trace[0]["probe_count"] == 1
    assert trace[0]["realized_probe_fraction"] == pytest.approx(1 / 9)
