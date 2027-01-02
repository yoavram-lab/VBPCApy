"""Fully factorial variational PCA (VBPCAd), numerical core.

Implements the posterior of Ilin and Raiko (2010), Section 6.3 and Appendix D:
every loading, score and mean has its own independent Gaussian posterior, so
no component-by-component covariance matrix is ever formed. Arrays are
samples x components and features x components; observations are stored by row
(CSR) and by column, and only observed entries are visited.

The paper minimizes the objective with a gradient method, because updating the
parameters in turn can converge slowly. Here each mean is minimized exactly in
turn, which needs no step size and, up to rounding, never increases the
objective. Two joint moves remove the main sources of slow convergence: a
rescaling of loadings and scores in every iteration, and one rotation to
principal axes at the end of the warm-up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .factorial_update_kernels import sweep

if TYPE_CHECKING:
    import scipy.sparse as sp

    from ._types import Float64Array, IndexArray

_TINY = float(np.finfo(np.float64).tiny)
# Entries of the small linear systems solved at once by ``project``.
_PROJECTION_BLOCK = 1 << 20
# Growth of a component per iteration that shows a fit is still changing.
_GROWTH = 1e-3


@dataclass(frozen=True)
class FactorialPriors:
    """Hyperparameters and the number of iterations with fixed broad priors."""

    hp_va: float
    hp_vb: float
    hp_v: float
    warmup: int


@dataclass
class FactorialState:
    """Posterior means and variances of every parameter, updated in place."""

    scores: Float64Array
    scores_var: Float64Array
    loadings: Float64Array
    loadings_var: Float64Array
    mean: Float64Array
    mean_var: Float64Array
    prior_var: Float64Array
    mean_prior_var: float
    noise_var: float


@dataclass(frozen=True)
class SweepStatistics:
    """Per-row residual statistics returned by one kernel sweep."""

    squared: Float64Array
    spread: Float64Array
    count: IndexArray
    residual_sum: Float64Array


@dataclass(frozen=True)
class CompressedRows:
    """Observed entries of one orientation with 64-bit indices."""

    indptr: IndexArray
    indices: IndexArray
    data: Float64Array

    @classmethod
    def from_csr(cls, matrix: sp.csr_array) -> CompressedRows:
        """Borrow values and widen indices once, before iterating.

        Returns:
            The same observations, ready for the kernel.
        """
        return cls(
            matrix.indptr.astype(np.int64, copy=False),
            matrix.indices.astype(np.int64, copy=False),
            np.asarray(matrix.data, dtype=np.float64),
        )


def update_scores(
    rows: CompressedRows,
    state: FactorialState,
    *,
    num_cpu: int,
) -> SweepStatistics:
    """Update every score mean and variance given the loadings.

    Returns:
        Residual statistics for each sample.
    """
    return SweepStatistics(
        *sweep(
            rows.indptr,
            rows.indices,
            rows.data,
            state.loadings,
            state.loadings_var,
            np.ones(state.scores.shape[1]),
            np.zeros(state.scores.shape[0]),
            state.mean,
            state.noise_var,
            state.scores,
            state.scores_var,
            num_cpu,
        )
    )


def _update_loadings(
    columns: CompressedRows, state: FactorialState, *, num_cpu: int
) -> SweepStatistics:
    return SweepStatistics(
        *sweep(
            columns.indptr,
            columns.indices,
            columns.data,
            state.scores,
            state.scores_var,
            1.0 / state.prior_var,
            state.mean,
            np.zeros(state.scores.shape[0]),
            state.noise_var,
            state.loadings,
            state.loadings_var,
            num_cpu,
        )
    )


def _rescale(state: FactorialState, priors: FactorialPriors) -> None:
    """Move scale between scores and loadings to the optimum of the objective.

    Multiplying a component's loadings and dividing its scores by the same
    number leaves the fit unchanged and keeps the posterior factorial.
    """
    energy = np.sum(state.scores**2 + state.scores_var, axis=0)
    squared = (energy + 2.0 * priors.hp_va / state.prior_var) / (
        state.scores.shape[0] + 2.0 * priors.hp_vb
    )
    scale = np.sqrt(np.maximum(squared, _TINY))
    state.scores /= scale
    state.scores_var /= scale**2
    state.loadings *= scale
    state.loadings_var *= scale**2
    state.prior_var *= scale**2


def align_to_principal_axes(state: FactorialState) -> None:
    """Rotate the means so that scores and loadings are orthogonal.

    The rotation keeps the reconstruction. A factorial posterior fits best near
    these axes, and reaching them by updating one component at a time is slow.
    Variances are only approximated here; the next updates replace them.
    """
    energy, axes = np.linalg.eigh(state.scores.T @ state.scores / len(state.scores))
    largest = float(np.max(energy, initial=0.0))
    if largest <= _TINY:
        return
    spread = np.sqrt(np.maximum(energy, 1e-12 * largest))
    to_scores, to_loadings = axes / spread, axes * spread
    loadings = state.loadings @ to_loadings
    rotation = np.linalg.eigh(loadings.T @ loadings)[1]
    to_scores, to_loadings = to_scores @ rotation, to_loadings @ rotation
    state.scores = np.ascontiguousarray(state.scores @ to_scores)
    state.scores_var = np.ascontiguousarray(state.scores_var @ to_scores**2)
    state.loadings = np.ascontiguousarray(state.loadings @ to_loadings)
    state.loadings_var = np.ascontiguousarray(state.loadings_var @ to_loadings**2)


def _update_mean(
    state: FactorialState, stats: SweepStatistics
) -> tuple[Float64Array, Float64Array]:
    """Update the feature means and return corrected residual sums of squares.

    Returns:
        Squared residuals per feature after the update, and mean variances.
    """
    count = stats.count.astype(np.float64)
    denominator = count * state.mean_prior_var + state.noise_var
    updated = (
        state.mean_prior_var * (stats.residual_sum + count * state.mean) / denominator
    )
    step = updated - state.mean
    state.mean = updated
    state.mean_var = state.noise_var * state.mean_prior_var / denominator
    squared = stats.squared - 2.0 * step * stats.residual_sum + count * step**2
    return np.maximum(squared, 0.0), state.mean_var


def project(  # noqa: PLR0913, PLR0914 - fixed posterior inputs and bounded block solves
    rows: CompressedRows,
    loadings: Float64Array,
    loadings_var: Float64Array,
    mean: Float64Array,
    noise_var: float,
    *,
    covariance: bool = False,
) -> tuple[Float64Array, Float64Array | None]:
    """Return score means for new rows with everything else fixed.

    With the loadings fixed, a row's score means minimize a convex quadratic.
    Updating them in turn can take many thousands of sweeps when loadings are
    nearly collinear over the observed features, so its small linear system is
    solved directly.
    """
    n_rows, rank = rows.indptr.size - 1, loadings.shape[1]
    means = np.zeros((n_rows, rank))
    covariances = np.empty((n_rows, rank, rank)) if covariance else None
    if not rank:
        return means, covariances
    diagonal = np.arange(rank)
    block = max(1, _PROJECTION_BLOCK // rank**2)
    for start in range(0, n_rows, block):
        stop = min(start + block, n_rows)
        system = np.empty((stop - start, rank, rank))
        target = np.empty((stop - start, rank))
        for i in range(start, stop):
            entries = slice(rows.indptr[i], rows.indptr[i + 1])
            observed = rows.indices[entries]
            basis = loadings[observed]
            system[i - start] = basis.T @ basis
            system[i - start, diagonal, diagonal] += (
                loadings_var[observed].sum(axis=0) + noise_var
            )
            target[i - start] = (rows.data[entries] - mean[observed]) @ basis
        # A unit diagonal avoids overflow and makes the rounding term relative.
        size = np.sqrt(system[:, diagonal, diagonal])
        system /= size[:, :, None] * size[:, None, :]
        system[:, diagonal, diagonal] += rank * np.finfo(np.float64).eps
        solved = np.linalg.solve(system, (target / size)[:, :, None])[:, :, 0]
        means[start:stop] = solved / size
        if covariances is not None:
            inverse = np.linalg.solve(
                system, np.broadcast_to(np.eye(rank), system.shape)
            )
            covariances[start:stop] = (
                noise_var * inverse / size[:, :, None] / size[:, None, :]
            )
            empty = np.diff(rows.indptr[start : stop + 1]) == 0
            covariances[start:stop][empty] = np.eye(rank)
    return means, covariances


def component_sizes(state: FactorialState) -> Float64Array:
    """Return each component's loading norm times its score norm."""
    sizes: Float64Array = np.linalg.norm(state.loadings, axis=0) * np.linalg.norm(
        state.scores, axis=0
    )
    return sizes


def still_growing(previous: Float64Array, current: Float64Array) -> bool:
    """Return whether any component grew appreciably in one iteration.

    A component can recover from almost nothing. Its share of the objective is
    tiny at first, so a small decrease alone does not show that a fit is done.
    """
    return bool(np.any(current > (1.0 + _GROWTH) * previous))


def _gaussian_divergence(
    mean: Float64Array, var: Float64Array, prior: Float64Array | float
) -> float:
    """Return the summed KL divergence from zero-mean Gaussian priors."""
    ratio = var / prior
    return float(np.sum((mean**2) / prior + ratio - np.log(ratio) - 1.0) / 2.0)


def iterate(  # noqa: PLR0913 - independent solver inputs
    rows: CompressedRows,
    columns: CompressedRows,
    state: FactorialState,
    priors: FactorialPriors,
    *,
    adapt: bool,
    bias: bool,
    num_cpu: int,
) -> float:
    """Run one full pass over all parameters.

    Returns:
        The objective: negative evidence lower bound plus the (constant-free)
        penalties implied by the hyperparameters. Once the warm-up is over it
        never increases, up to rounding.
    """
    update_scores(rows, state, num_cpu=num_cpu)
    if adapt and state.scores.shape[1]:
        _rescale(state, priors)
    stats = _update_loadings(columns, state, num_cpu=num_cpu)
    squared = stats.squared
    if bias:
        squared, _ = _update_mean(state, stats)
    n_obs = float(columns.data.size)
    total = float(
        np.sum(squared)
        + np.sum(stats.spread)
        + np.sum(stats.count * state.mean_var)
        + 2.0 * priors.hp_v
    )
    weight = n_obs + 2.0 * priors.hp_v
    state.noise_var = max(total / weight, _TINY)
    n_features = state.loadings.shape[0]
    if adapt:
        denominator = n_features + 2.0 * priors.hp_vb
        state.prior_var = np.maximum(
            (
                np.sum(state.loadings**2 + state.loadings_var, axis=0)
                + 2.0 * priors.hp_va
            )
            / denominator,
            _TINY,
        )
        if bias:
            state.mean_prior_var = max(
                float(np.sum(state.mean**2 + state.mean_var) + 2.0 * priors.hp_va)
                / denominator,
                _TINY,
            )
    objective = 0.5 * (n_obs * np.log(2.0 * np.pi) + weight * np.log(state.noise_var))
    objective += 0.5 * total / state.noise_var
    objective += _gaussian_divergence(state.scores, state.scores_var, 1.0)
    objective += _gaussian_divergence(
        state.loadings, state.loadings_var, state.prior_var
    )
    objective += float(
        np.sum(priors.hp_vb * np.log(state.prior_var) + priors.hp_va / state.prior_var)
    )
    if bias:
        objective += _gaussian_divergence(
            state.mean, state.mean_var, state.mean_prior_var
        )
        objective += priors.hp_vb * float(np.log(state.mean_prior_var))
        objective += priors.hp_va / state.mean_prior_var
    return float(objective)
