"""Native masked updates agree with the equations written out in NumPy."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from vbpca_py import dense_update_kernels, noise_update_kernels, sparse_update_kernels

NOISE = 0.3


def _covariances(rng: np.random.Generator, count: int, rank: int) -> np.ndarray:
    root = rng.normal(size=(count, rank, rank + 1))
    return 0.1 * root @ root.transpose(0, 2, 1)


def _posterior(x, mask, factors, covariances, prior):
    """Return means and covariances of the columns' latent vectors."""
    outer = np.einsum("ir,is->irs", factors, factors)
    if covariances is not None:
        outer += covariances
    precision = prior + np.einsum("ij,irs->jrs", mask.astype(float), outer)
    rhs = np.einsum("ij,ir->jr", np.where(mask, x, 0.0), factors)
    means = np.linalg.solve(precision, rhs[:, :, None])[:, :, 0]
    return means, NOISE * np.linalg.inv(precision)


@pytest.fixture(params=[(1, 0.4), (3, 0.15), (6, 0.5), (9, 0.9)], ids=str)
def problem(request):
    rank, density = request.param
    rng = np.random.default_rng(rank)
    shape = (14, 23)
    mask = rng.random(shape) < density
    mask[:, 0] = False  # a sample without observations keeps its prior
    x = np.where(mask, rng.normal(size=shape), 0.0)
    return {
        "x": x,
        "mask": mask,
        "loadings": rng.normal(size=(14, rank)),
        "scores": rng.normal(size=(rank, 23)),
        "av": _covariances(rng, 14, rank),
        "sv": _covariances(rng, 23, rank),
        "prior": np.diag(rng.uniform(0.5, 2.0, size=rank)),
    }


@pytest.mark.parametrize("with_covariances", [True, False])
@pytest.mark.parametrize("num_cpu", [1, 3])
def test_masked_updates_match_the_equations(problem, with_covariances, num_cpu):
    x, mask = problem["x"], problem["mask"]
    av = problem["av"] if with_covariances else None
    sv = problem["sv"] if with_covariances else None
    rank = problem["loadings"].shape[1]
    scores = _posterior(x, mask, problem["loadings"], av, NOISE * np.eye(rank))
    loadings = _posterior(x.T, mask.T, problem["scores"].T, sv, problem["prior"])

    common = {"noise_var": NOISE, "return_covariances": True, "num_cpu": num_cpu}
    pattern = sp.csc_matrix(mask, dtype=float)
    pattern.data = x.T[mask.T]
    by_row = pattern.tocsr()
    results = [
        (
            sparse_update_kernels.score_update_sparse_nopattern(
                pattern.data,
                pattern.indices,
                pattern.indptr,
                problem["loadings"],
                av,
                **common,
            ),
            sparse_update_kernels.loadings_update_sparse_nopattern(
                by_row.data,
                by_row.indices,
                by_row.indptr,
                problem["scores"],
                sv,
                problem["prior"],
                **common,
            ),
        )
    ]
    results.extend(
        (
            dense_update_kernels.score_update_dense_masked_nopattern(
                x,
                mask,
                problem["loadings"],
                av,
                use_complement=complement,
                **common,
            ),
            dense_update_kernels.loadings_update_dense_masked_nopattern(
                x,
                mask,
                problem["scores"],
                sv,
                problem["prior"],
                use_complement=complement,
                **common,
            ),
        )
        for complement in (False, True)
    )
    for score_result, loading_result in results:
        np.testing.assert_allclose(score_result["scores"].T, scores[0], atol=1e-10)
        np.testing.assert_allclose(
            score_result["score_covariances"], scores[1], atol=1e-10
        )
        np.testing.assert_allclose(loading_result["loadings"], loadings[0], atol=1e-10)
        np.testing.assert_allclose(
            loading_result["loading_covariances"], loadings[1], atol=1e-10
        )


@pytest.mark.parametrize("with_covariances", [True, False])
@pytest.mark.parametrize("order", ["by-sample", "by-feature", "shuffled"])
@pytest.mark.parametrize("num_cpu", [1, 3])
def test_noise_sum_matches_the_equation(problem, with_covariances, order, num_cpu):
    rows, columns = (index.astype(np.int32) for index in problem["mask"].nonzero())
    permutation = {
        "by-sample": np.lexsort((rows, columns)),
        "by-feature": np.lexsort((columns, rows)),
        "shuffled": np.random.default_rng(0).permutation(len(rows)),
    }[order]
    rows, columns = rows[permutation], columns[permutation]
    w, z = problem["loadings"][rows], problem["scores"].T[columns]
    sv = problem["sv"][columns]
    expected = np.einsum("nr,nrs,ns->", w, sv, w)
    if with_covariances:
        av = problem["av"][rows]
        expected += np.einsum("nr,nrs,ns->", z, av, z) + np.einsum("nrs,nrs->", av, sv)
    actual = noise_update_kernels.noise_sxv_sum(
        rows,
        columns,
        problem["loadings"],
        problem["scores"],
        problem["sv"],
        problem["av"] if with_covariances else None,
        num_cpu,
    )
    assert actual == pytest.approx(expected, rel=1e-12)
