"""Variational PCA with a fully factorial posterior, for many components."""

from __future__ import annotations

from importlib.metadata import version
from numbers import Integral
from typing import Self, cast

import numpy as np
import scipy.sparse as sp

from ._base_estimator import LinearGaussianEstimator
from ._factorial import (
    CompressedRows,
    FactorialPriors,
    FactorialState,
    align_to_principal_axes,
    component_sizes,
    iterate,
    project,
    still_growing,
)
from ._fit_record import _plain
from ._memory import check_dense_output_budget, resolve_max_dense_bytes
from ._projection import ProjectionPosterior
from ._types import Float64Array, IndexArray, Matrix  # noqa: TC001 - runtime annotation resolution
from ._validation import require_training_observations, validate_rank

__all__ = ["FactorialVBPCA"]


class FactorialVBPCA(LinearGaussianEstimator):
    """Variational PCA in which every parameter has its own independent posterior.

    This is the VBPCAd algorithm of Ilin and Raiko (2010). ``VBPCA`` keeps a
    full covariance matrix between the components of each sample and feature;
    this class keeps only variances. An iteration then costs time proportional
    to observed entries x components instead of observed entries x components
    squared, and memory proportional to the size of the factors.

    It is a different approximation, not a faster way to the same answer.
    Ignoring the covariances can make the reported variances too small, and
    results such as the number of retained components can differ from
    ``VBPCA``. It is meant for large, sparse data with many components.

    The data are divided internally by one overall root mean square, taken about
    the observed feature means when ``bias=True``. The fit therefore does not
    depend on the units of ``X``. ``hp_va``, ``hp_v`` and ``va_init`` refer to
    these standardized values, so settings tuned for ``VBPCA`` do not carry over
    unless the data already have unit scale.

    Args:
        n_components: Number of components, at most min(n_samples, n_features).
        bias: Whether to fit a mean for each feature.
        maxiters: Largest number of iterations.
        tol: Stop once an iteration lowers ``objective_`` by at most this much
            per observed entry and no component is still growing. Convergence
            can be slow; see ``converged_``.
        niter_broadprior: Iterations at the start with fixed, broad priors.
            They let every component pick up signal before pruning begins.
        hp_va: Inverse-gamma scale of the prior variances. It must be
            positive when ``hp_vb`` is.
        hp_vb: Inverse-gamma shape of the prior variances.
        hp_v: Inverse-gamma parameter of the noise variance.
        va_init: Prior variance during the broad-prior iterations.
        random_state: Seed or generator for the starting loadings.
        num_cpu: Number of threads; None chooses automatically. Results do not
            depend on it.
        max_dense_bytes: Limit for dense outputs, as in ``VBPCA``.

    Attributes:
        components_: Loading means, shape (n_components, n_features), ordered
            by decreasing size.
        components_variance_: Loading variances, same shape.
        scores_: Training score means, shape (n_samples, n_components).
        scores_variance_: Training score variances, same shape.
        mean_: Feature means, shape (n_features,).
        mean_variance_: Variances of the feature means.
        noise_variance_: Observation-noise variance.
        prior_variances_: Loading-prior variances, shape (n_components,).
        component_relevance_: Normalized products of loading and score norms,
            used by ``effective_rank``.
        objective_: Objective after each iteration (negative evidence lower
            bound plus hyperparameter penalties, up to a constant). Up to
            rounding, it does not increase after the broad-prior iterations.
        n_iter_: Number of iterations.
        converged_: Whether the ``tol`` rule stopped the fit before
            ``maxiters``. It means that the last change was small, not that
            the remaining distance to the solution is.
        convergence_reason_: ``"objective"`` if the stopping rule fired, or
            ``"maxiters"`` if all requested iterations ran.
        data_scale_: Overall observed RMS used to standardize this fit.
        settings_: Versioned JSON-compatible snapshot of the resolved parameters,
            initial random-generator state, data scale and termination details.
            Automatic thread counts can vary by sweep and are not measured.

    References:
        Ilin, A. and Raiko, T. (2010). Practical Approaches to Principal
        Component Analysis in the Presence of Missing Values. Journal of
        Machine Learning Research, 11, 1957-2000. Section 6.3, Appendix D.
        https://jmlr.org/papers/v11/ilin10a.html

    Examples:
        >>> import numpy as np
        >>> from vbpca_py import FactorialVBPCA
        >>> rng = np.random.default_rng(0)
        >>> x = rng.normal(size=(60, 2)) @ rng.normal(size=(2, 10))
        >>> x += 0.1 * rng.normal(size=x.shape)
        >>> x[rng.random(x.shape) < 0.2] = np.nan
        >>> model = FactorialVBPCA(5, random_state=0).fit(x)
        >>> model.effective_rank()
        2
        >>> value, variance = model.predict_cells(
        ...     [0, 1], [3, 4], return_variance=True
        ... )
        >>> value.shape, bool((variance > 0).all())
        ((2,), True)
    """

    components_variance_: Float64Array
    scores_: Float64Array
    scores_variance_: Float64Array
    mean_variance_: Float64Array
    prior_variances_: Float64Array
    objective_: Float64Array
    n_iter_: int
    converged_: bool
    convergence_reason_: str
    data_scale_: float
    settings_: dict[str, object]

    def __init__(  # noqa: PLR0913 - sklearn exposes parameters individually
        self,
        n_components: int = 2,
        *,
        bias: bool = True,
        maxiters: int = 1000,
        tol: float = 1e-6,
        niter_broadprior: int = 20,
        hp_va: float = 0.001,
        hp_vb: float = 0.001,
        hp_v: float = 0.001,
        va_init: float = 1000.0,
        random_state: int | np.random.Generator | None = None,
        num_cpu: int | None = None,
        max_dense_bytes: int | None = None,
    ) -> None:
        """Store parameters; they are checked by ``fit``."""
        self.n_components = n_components
        self.bias = bias
        self.maxiters = maxiters
        self.tol = tol
        self.niter_broadprior = niter_broadprior
        self.hp_va = hp_va
        self.hp_vb = hp_vb
        self.hp_v = hp_v
        self.va_init = va_init
        self.random_state = random_state
        self.num_cpu = num_cpu
        self.max_dense_bytes = max_dense_bytes

    def _priors(self) -> FactorialPriors:
        """Check numeric parameters.

        Returns:
            The hyperparameters for the solver.

        Raises:
            ValueError: A parameter is out of range.
        """
        for name, smallest in (("maxiters", 1), ("niter_broadprior", 0)):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < smallest:
                msg = f"{name} must be an integer of at least {smallest}"
                raise ValueError(msg)
        for name in ("tol", "hp_va", "hp_vb", "hp_v"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0):
                msg = f"{name} must be finite and nonnegative"
                raise ValueError(msg)
        if not (np.isfinite(self.va_init) and self.va_init > 0):
            msg = "va_init must be finite and positive"
            raise ValueError(msg)
        if self.hp_vb > 0 and self.hp_va == 0:
            msg = "hp_va must be positive when hp_vb is positive"
            raise ValueError(msg)
        if self.num_cpu is not None and not isinstance(self.num_cpu, Integral):
            msg = "num_cpu must be an integer or None"
            raise ValueError(msg)
        return FactorialPriors(
            hp_va=float(self.hp_va),
            hp_vb=float(self.hp_vb),
            hp_v=float(self.hp_v),
            warmup=int(self.niter_broadprior),
        )

    def fit(
        self,
        X: object,
        y: object = None,  # noqa: ARG002 - unsupervised estimator protocol
        *,
        mask: object | None = None,
    ) -> Self:
        """Fit samples x features with missing entries.

        ``y`` is ignored. NaNs and entries absent from sparse input are
        missing; stored sparse zeros are observations. ``mask`` optionally marks
        observed entries, as in ``VBPCA.fit``.

        Returns:
            This fitted estimator. Invalid parameters or observations raise
            ValueError.
        """
        self._clear_fit_state()
        try:
            return self._fit_observations(X, mask)
        except Exception:
            self._clear_fit_state()
            raise

    def fit_transform(
        self, X: object, y: object = None, *, mask: object | None = None
    ) -> Float64Array:
        """Fit and then condition the same rows on the fitted loadings.

        Args:
            X: Samples x features table.
            y: Ignored.
            mask: Optional observation mask, used by both steps.

        Returns:
            Score means as returned by ``transform``. The training means of the
            joint fit are in ``scores_``.
        """
        return self.fit(X, y, mask=mask).transform(X, mask=mask)

    def _fit_observations(self, X: object, mask: object | None) -> Self:
        priors = self._priors()
        data = self._validate_observations(X, mask, reset=True)
        rank = validate_rank(self.n_components, data.shape)
        require_training_observations(data, None)
        rows = _observed_csr(data)
        count = np.bincount(rows.indices, minlength=rows.shape[1])
        mean = np.zeros(rows.shape[1])
        if self.bias:
            mean = np.bincount(rows.indices, rows.data, rows.shape[1]) / count
        scale = float(np.sqrt(np.mean((rows.data - mean[rows.indices]) ** 2)))
        if not np.isfinite(scale):
            msg = "X is too large to standardize without overflow"
            raise ValueError(msg)
        scale = scale if scale > 0.0 else 1.0
        rows = sp.csr_array(
            (rows.data / scale, rows.indices, rows.indptr), shape=rows.shape
        )
        state = self._initial_state(rows.shape, rank, mean / scale)
        self._run(rows, state, priors)
        self._publish(state, scale)
        self.data_scale_ = scale
        self.convergence_reason_ = "objective" if self.converged_ else "maxiters"
        self.settings_ = {
            "schema_version": 1,
            "vbpca_py": version("vbpca_py"),
            "estimator": "FactorialVBPCA",
            "parameters": {
                "n_components": rank,
                "bias": bool(self.bias),
                "maxiters": int(self.maxiters),
                "tol": float(self.tol),
                "niter_broadprior": priors.warmup,
                "hp_va": priors.hp_va,
                "hp_vb": priors.hp_vb,
                "hp_v": priors.hp_v,
                "va_init": float(self.va_init),
                "num_cpu": None if self.num_cpu is None else int(self.num_cpu),
                "max_dense_bytes": resolve_max_dense_bytes(self.max_dense_bytes),
            },
            "initial_random_state": self._initial_random_state_,
            "data_scale": scale,
            "mask": mask is not None,
            "n_observed": int(rows.nnz),
            "n_iter": self.n_iter_,
            "convergence_reason": self.convergence_reason_,
            "thread_policy": "automatic per sweep"
            if _threads(self.num_cpu) <= 0
            else "explicit",
            "objective_units": "internally scaled data",
        }
        return self

    def _initial_state(
        self, shape: tuple[int, int], rank: int, mean: Float64Array
    ) -> FactorialState:
        rng = np.random.default_rng(self.random_state)
        self._initial_random_state_ = _plain(rng.bit_generator.state)
        n_samples, n_features = shape
        loadings = np.linalg.qr(rng.normal(size=(n_features, rank)))[0]
        return FactorialState(
            scores=np.zeros((n_samples, rank)),
            scores_var=np.ones((n_samples, rank)),
            loadings=np.ascontiguousarray(loadings),
            loadings_var=np.full((n_features, rank), 1e-3),
            mean=mean,
            mean_var=np.zeros(n_features),
            prior_var=np.full(rank, float(self.va_init)),
            # Broad relative to the observed means, however large they are.
            mean_prior_var=float(self.va_init) * max(1.0, float(np.mean(mean**2))),
            noise_var=1.0,
        )

    def _run(
        self, rows: sp.csr_array, state: FactorialState, priors: FactorialPriors
    ) -> None:
        by_row = CompressedRows.from_csr(rows)
        by_column = CompressedRows.from_csr(sp.csr_array(rows.T))
        trace: list[float] = []
        self.converged_ = False
        sizes = component_sizes(state)
        for iteration in range(1, int(self.maxiters) + 1):
            if iteration == priors.warmup + 1 > 1:
                align_to_principal_axes(state)
            trace.append(
                iterate(
                    by_row,
                    by_column,
                    state,
                    priors,
                    adapt=iteration > priors.warmup,
                    bias=self.bias,
                    num_cpu=_threads(self.num_cpu),
                )
            )
            previous, sizes = sizes, component_sizes(state)
            # The first adaptive iteration changes the priors, so compare
            # only iterations that both follow it.
            if iteration > priors.warmup + 1:
                decrease = trace[-2] - trace[-1]
                if decrease <= self.tol * rows.nnz and not still_growing(
                    previous, sizes
                ):
                    self.converged_ = True
                    break
        self.n_iter_ = len(trace)
        self.objective_ = np.asarray(trace, dtype=np.float64)

    def _publish(self, state: FactorialState, scale: float) -> None:
        """Store fitted values in the units of the data, largest component first."""
        size = component_sizes(state)
        order = np.argsort(-size, kind="stable")
        self.components_ = state.loadings[:, order].T * scale
        self.components_variance_ = state.loadings_var[:, order].T * scale**2
        self.scores_ = state.scores[:, order]
        self.scores_variance_ = state.scores_var[:, order]
        self.mean_ = state.mean * scale
        self.mean_variance_ = state.mean_var * scale**2
        self.noise_variance_ = state.noise_var * scale**2
        self.prior_variances_ = state.prior_var[order] * scale**2
        total = float(np.sum(size))
        self.component_relevance_ = size[order] / total if total > 0 else size[order]

    def transform(self, X: object, *, mask: object | None = None) -> Float64Array:
        """Return score means for new rows under the fitted loadings.

        Args:
            X: Samples x features table with the fitted feature order.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Score means of shape (n_samples, n_components).
        """
        means, _ = self._project(X, mask, covariance=False)
        return means

    def transform_posterior(
        self, X: object, *, mask: object | None = None
    ) -> ProjectionPosterior:
        """Return conditional score means and full covariances for new rows.

        The fixed loading posterior contributes its second moments to the
        Gaussian precision. The resulting conditional score covariance is full,
        even though the training posterior stores independent score variances.
        This is a variational conditional approximation, not an integration of
        the exact joint posterior over fitted loadings and scores.

        Args:
            X: Samples x features table in the fitted feature order.
            mask: Optional observation mask, as in ``transform``.

        Returns:
            Fresh owned means (n,q) and covariances (n,q,q). Wholly missing
            rows retain zero means and identity covariance from the score prior.

        Invalid observations or an exceeded combined output budget raise ValueError.
        """
        means, covariance = self._project(X, mask, covariance=True)
        return ProjectionPosterior(means, cast("Float64Array", covariance))

    def _project(
        self, X: object, mask: object | None, *, covariance: bool
    ) -> tuple[Float64Array, Float64Array | None]:
        return self._project_validated(
            self._projection_input(X, mask),
            covariance=covariance,
            max_dense_bytes=resolve_max_dense_bytes(self.max_dense_bytes),
        )

    def _project_validated(
        self, data: Matrix, *, covariance: bool, max_dense_bytes: int | None
    ) -> tuple[Float64Array, Float64Array | None]:
        rows = _observed_csr(data)
        rank = self.components_.shape[0]
        check_dense_output_budget(
            (rows.shape[0], rank + rank * rank if covariance else rank),
            max_dense_bytes,
            operation="Conditional projection outputs",
        )
        return project(
            CompressedRows.from_csr(rows),
            self.components_.T,
            self.components_variance_.T,
            self.mean_,
            self.noise_variance_,
            covariance=covariance,
        )

    def _cell_variance(self, rows: IndexArray, columns: IndexArray) -> Float64Array:
        s, s_var = self.scores_[rows], self.scores_variance_[rows]
        w, w_var = (
            self.components_[:, columns].T,
            self.components_variance_[:, columns].T,
        )
        variance: Float64Array = (
            np.einsum("nk,nk->n", s**2 + s_var, w_var)
            + np.einsum("nk,nk->n", s_var, w**2)
            + self.mean_variance_[columns]
        )
        return variance

    def _conditional_cell_variance(
        self, scores: Float64Array, covariance: Float64Array, columns: IndexArray
    ) -> Float64Array:
        weights = self.components_[:, columns].T
        loading_variance = self.components_variance_[:, columns].T
        variance: Float64Array = np.einsum("nk,nkl,nl->n", weights, covariance, weights)
        second_moment = np.diagonal(covariance, axis1=1, axis2=2) + scores**2
        variance += np.einsum("nk,nk->n", loading_variance, second_moment)
        variance += self.mean_variance_[columns]
        return variance


def _threads(num_cpu: int | None) -> int:
    return 0 if num_cpu is None else int(num_cpu)


def _observed_csr(data: Matrix) -> sp.csr_array:
    """Store observed entries by row; zeros that were observed stay stored.

    Returns:
        Compressed rows holding exactly the observed entries.
    """
    if sp.issparse(data):
        return sp.csr_array(data)
    dense = np.asarray(data, dtype=np.float64)
    observed = ~np.isnan(dense)
    indptr = np.concatenate(([0], np.cumsum(observed.sum(axis=1))))
    return sp.csr_array(
        (dense[observed], np.nonzero(observed)[1], indptr), shape=dense.shape
    )
