"""Sums over observed cells by matrix products equal the sums cell by cell."""

from __future__ import annotations

import numpy as np
import pytest

from vbpca_py import VBPCA
from vbpca_py.dense_update_kernels import (
    loadings_update_dense_masked_nopattern,
    score_update_dense_masked_nopattern,
)
from vbpca_py.noise_update_kernels import noise_sxv_sum

NOISE = 0.3


def _covariances(rng: np.random.Generator, count: int, rank: int) -> np.ndarray:
    factors = rng.normal(size=(count, rank, rank))
    return factors @ factors.transpose(0, 2, 1) / rank


def _problem(
    shape: tuple[int, int], rank: int, missing: float
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    mask = rng.random(shape) >= missing
    mask[:, 0] = mask[0] = True
    return {
        "mask": mask,
        "x": np.where(mask, rng.normal(size=shape), 0.0),
        "a": rng.normal(size=(shape[0], rank)),
        "s": rng.normal(size=(rank, shape[1])),
        "av": _covariances(rng, shape[0], rank),
        "sv": _covariances(rng, shape[1], rank),
    }


# More than one batch of outputs and block of items, a batch with one output, and
# both sides of the limit for the use of a product.
PROBLEMS = [
    ((70, 300), 5, 0.3),
    ((300, 65), 4, 0.5),
    ((70, 300), 5, 0.8),
    ((9, 20), 1, 0.2),
    # Several threads share the items, with one or several blocks in each chunk. The
    # covariances are large enough for products in the noise update, with the cells
    # sorted by sample in the first case and by feature in the others.
    ((4500, 9), 12, 0.3),
    ((9, 4500), 12, 0.3),
    ((66, 500), 32, 0.3),
]


@pytest.mark.parametrize(("shape", "rank", "missing"), PROBLEMS)
@pytest.mark.parametrize("complement", [False, True])
def test_updates_solve_the_observed_systems(
    shape: tuple[int, int], rank: int, missing: float, *, complement: bool
) -> None:
    """The reference builds each system from the observed rows or columns."""
    p = _problem(shape, rank, missing)
    eye = np.eye(rank)
    score_args = {
        "x_data": p["x"],
        "mask": p["mask"],
        "loadings": p["a"],
        "loading_covariances": p["av"],
        "noise_var": NOISE,
        "use_complement": complement,
    }
    loading_args = {
        "x_data": p["x"],
        "mask": p["mask"],
        "scores": p["s"],
        "score_covariances": p["sv"],
        "prior_prec": 2 * eye,
        "noise_var": NOISE,
        "use_complement": complement,
    }
    scores = score_update_dense_masked_nopattern(**score_args, num_cpu=1)
    loadings = loadings_update_dense_masked_nopattern(**loading_args, num_cpu=1)

    for j in range(shape[1]):
        seen = p["mask"][:, j]
        a = p["a"][seen]
        system = a.T @ a + p["av"][seen].sum(axis=0) + NOISE * eye
        expected = np.linalg.solve(system, a.T @ p["x"][seen, j])
        np.testing.assert_allclose(
            scores["scores"][:, j], expected, rtol=1e-9, atol=1e-13
        )
        np.testing.assert_allclose(
            scores["score_covariances"][j],
            NOISE * np.linalg.inv(system),
            rtol=1e-9,
            atol=1e-13,
        )
    for i in range(shape[0]):
        seen = p["mask"][i]
        s = p["s"][:, seen]
        system = s @ s.T + p["sv"][seen].sum(axis=0) + 2 * eye
        expected = np.linalg.solve(system, s @ p["x"][i, seen])
        np.testing.assert_allclose(
            loadings["loadings"][i], expected, rtol=1e-9, atol=1e-13
        )
        np.testing.assert_allclose(
            loadings["loading_covariances"][i],
            NOISE * np.linalg.inv(system),
            rtol=1e-9,
            atol=1e-13,
        )
    for cpus in (2, 4, 7):
        for kernel, arguments, first in (
            (score_update_dense_masked_nopattern, score_args, scores),
            (loadings_update_dense_masked_nopattern, loading_args, loadings),
        ):
            other = kernel(**arguments, num_cpu=cpus)
            for name, value in first.items():
                np.testing.assert_array_equal(other[name], value)


@pytest.mark.parametrize("value", [np.inf, np.nan, 1e200])
def test_a_term_that_is_not_finite_stays_in_its_outputs(value: float) -> None:
    """A matrix product would multiply it by zero for the other outputs."""
    p = _problem((60, 30), 4, 0.3)
    p["mask"][5] = False
    p["mask"][5, 7] = True
    p["a"][5] = value
    result = score_update_dense_masked_nopattern(
        x_data=p["x"],
        mask=p["mask"],
        loadings=p["a"],
        loading_covariances=p["av"],
        noise_var=NOISE,
        num_cpu=3,
    )
    others = np.delete(np.arange(30), 7)
    assert np.isfinite(result["scores"][:, others]).all()
    p["a"][5] = 0.0
    p["mask"][5, 7] = False
    clean = score_update_dense_masked_nopattern(
        x_data=p["x"],
        mask=p["mask"],
        loadings=p["a"],
        loading_covariances=p["av"],
        noise_var=NOISE,
        num_cpu=3,
    )
    np.testing.assert_allclose(
        result["scores"][:, others], clean["scores"][:, others], rtol=1e-9, atol=1e-13
    )


def _noise_reference(
    p: dict[str, np.ndarray], i: np.ndarray, j: np.ndarray, *, with_av: bool
) -> float:
    counts = np.zeros(p["mask"].shape)
    np.add.at(counts, (i, j), 1)
    a, s = p["a"], p["s"].T
    a_outer = (a[:, :, None] * a[:, None]).reshape(len(a), -1)
    s_outer = (s[:, :, None] * s[:, None]).reshape(len(s), -1)
    av, sv = p["av"].reshape(len(a), -1), p["sv"].reshape(len(s), -1)
    second_moments = a_outer @ sv.T
    if with_av:
        second_moments += av @ (s_outer + sv).T
    total = np.sum(counts * second_moments)
    return float(total)


@pytest.mark.parametrize(("shape", "rank", "missing"), PROBLEMS)
@pytest.mark.parametrize("with_av", [False, True])
@pytest.mark.parametrize("by_feature", [False, True])
def test_noise_sum_is_the_sum_over_observed_cells(
    shape: tuple[int, int],
    rank: int,
    missing: float,
    *,
    with_av: bool,
    by_feature: bool,
) -> None:
    """Cells can be sorted by sample or feature, and a repeated cell counts twice."""
    p = _problem(shape, rank, missing)
    i, j = np.nonzero(p["mask"])
    if not by_feature:
        order = np.argsort(j, kind="stable")
        i, j = i[order], j[order]
    for rows, columns in ((i, j), (np.r_[i[0], i], np.r_[j[0], j])):
        results = [
            noise_sxv_sum(
                ix=rows.astype(np.int32),
                jx=columns.astype(np.int32),
                loadings=p["a"],
                scores=p["s"],
                sv_by_col=p["sv"],
                loading_covariances=p["av"] if with_av else None,
                num_cpu=cpus,
            )
            for cpus in (1, 2, 4, 7)
        ]
        expected = _noise_reference(p, rows, columns, with_av=with_av)
        np.testing.assert_allclose(results, expected, rtol=1e-10)


@pytest.mark.parametrize("by_feature", [False, True])
def test_noise_sum_survives_an_overflowing_partial_sum(*, by_feature: bool) -> None:
    """A huge mean and a tiny covariance have a finite product in each cell."""
    p = _problem((9, 4500) if by_feature else (4500, 9), 12, 0.3)
    p["a"] *= 1e160
    p["sv"] *= 1e-200
    p["av"] *= 1e-20
    i, j = np.nonzero(p["mask"])
    if not by_feature:
        order = np.argsort(j, kind="stable")
        i, j = i[order], j[order]
    result = noise_sxv_sum(
        ix=i.astype(np.int32),
        jx=j.astype(np.int32),
        loadings=p["a"],
        scores=p["s"],
        sv_by_col=p["sv"],
        loading_covariances=p["av"],
        num_cpu=1,
    )
    a, sv = p["a"][i] * 1e-100, p["sv"][j] * 1e200
    expected = float(np.einsum("nk,nkl,nl->", a, sv, a))
    np.testing.assert_allclose(result, expected, rtol=1e-9)


def test_fits_do_not_depend_on_the_thread_count() -> None:
    """Batches have a fixed size, and their sums are added in one order."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(3600, 6)) @ rng.normal(size=(6, 30))
    x += rng.normal(size=x.shape)
    x[rng.random(x.shape) < 0.4] = np.nan
    fits = [
        VBPCA(
            n_components=12,
            maxiters=10,
            num_cpu=cpus,
            random_state=0,
            runtime_tuning="off",
        ).fit(x)
        for cpus in (1, 4)
    ]
    np.testing.assert_array_equal(fits[0].components_, fits[1].components_)
    assert fits[0].noise_variance_ == fits[1].noise_variance_
