"""Behavior shared by the full-covariance and factorial PCA estimators."""

from __future__ import annotations

from typing import Literal, cast

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_triangular
from sklearn.utils import Tags  # type: ignore[import-untyped]  # noqa: TC002 - runtime annotation resolution
from sklearn.utils.validation import check_array, check_is_fitted, validate_data  # type: ignore[import-untyped]

from ._feature_names import (
    FeatureNamesMixin,
    check_named_columns,
    empty_table_array,
    named_table_input,
)
from ._memory import check_dense_output_budget, resolve_max_dense_bytes
from ._native import TypedEstimator
from ._projection import row_log_likelihood
from ._types import (  # noqa: TC001 - runtime annotation resolution
    Float64Array,
    IndexArray,
    InputMask,
    InputMatrix,
    Matrix,
    ObjectArray,
)
from ._validation import check_raw_sparse_observations, observed_matrix

# Cells evaluated at once by ``predict_cells``.
_CELL_BLOCK = 65_536
_MOMENT_BLOCK = 1 << 20


class LinearGaussianEstimator(FeatureNamesMixin, TypedEstimator):
    """Input checks, reconstruction and scoring for a fitted linear-Gaussian model."""

    max_dense_bytes: int | None
    components_: Float64Array
    mean_: Float64Array
    noise_variance_: float
    component_relevance_: Float64Array
    scores_: Float64Array

    def __sklearn_tags__(self) -> Tags:  # noqa: PLW3201 - sklearn protocol
        """Advertise the implemented sparse, missing-data and float64 contracts.

        Returns:
            Native sklearn tags reflecting actual input/output behavior.
        """
        tags = cast("Tags", super().__sklearn_tags__())
        tags.input_tags.sparse = True
        tags.input_tags.allow_nan = True
        tags.transformer_tags.preserves_dtype = ["float64"]
        return tags

    def _validate_observations(
        self, X: object, mask: object | None, *, reset: bool
    ) -> Matrix:
        """Validate names/dimensions, then normalize observed values.

        Returns:
            Float64 observations with canonical missingness.

        Raises:
            ValueError: Feature names, dimensions or observations are invalid.
        """
        check_named_columns(X)
        check_raw_sparse_observations(X, mask)
        with named_table_input(self, X, reset=reset) as (validator, values):
            checked = cast(
                "InputMatrix",
                validate_data(
                    validator,
                    values,
                    reset=reset,
                    accept_sparse=["csr", "csc"],
                    dtype="numeric",
                    ensure_all_finite=False,
                ),
            )
        names = getattr(self, "feature_names_in_", None)
        if names is not None and np.unique(names).size != len(names):
            msg = "X has duplicate feature names"
            raise ValueError(msg)
        return observed_matrix(
            checked,
            cast("InputMask | None", mask),
            resolve_max_dense_bytes(self.max_dense_bytes),
        )

    def _clear_fit_state(self) -> None:
        """Invalidate learned state before fitting and after any fit failure."""
        for name in tuple(vars(self)):
            if name.endswith("_") or name in {"_av", "_sv", "_muv", "_pattern_index"}:
                delattr(self, name)

    def _projection_input(self, X: object, mask: object | None) -> Matrix:
        check_is_fitted(self, ["components_", "mean_", "noise_variance_"])
        return self._validate_observations(X, mask, reset=False)

    def _output_feature_names(self, input_features: ObjectArray) -> ObjectArray:  # noqa: ARG002
        return np.asarray(
            [f"vbpca{i}" for i in range(self.components_.shape[0])], dtype=object
        )

    def inverse_transform(self, Z: object) -> Float64Array:
        """Reconstruct samples x features from samples x components.

        Returns:
            The dense reconstruction.

        Raises:
            ValueError: Latent dimensions or the dense output budget are invalid.
        """
        check_is_fitted(self, ["components_", "mean_"])
        scores = cast(
            "Float64Array",
            check_array(empty_table_array(Z), dtype=np.float64, ensure_min_features=0),
        )
        if scores.shape[1] != self.components_.shape[0]:
            msg = "Z must have shape (n_samples, n_components)"
            raise ValueError(msg)
        check_dense_output_budget(
            (scores.shape[0], self.n_features_in_),
            resolve_max_dense_bytes(self.max_dense_bytes),
            operation="Inverse reconstruction",
        )
        restored: Float64Array = scores @ self.components_ + self.mean_
        return restored

    def predict_cells(
        self, rows: object, columns: object, *, return_variance: bool = False
    ) -> Float64Array | tuple[Float64Array, Float64Array]:
        """Reconstruct chosen cells of the training table.

        Unlike ``inverse_transform``, this never forms the full table, and it uses
        the posterior of the training scores.

        Args:
            rows: Integer sample indices.
            columns: Integer feature indices, one per row index.
            return_variance: Also return the posterior variance of each
                reconstructed value. Add ``noise_variance_`` for the variance of
                a new observation.

        Returns:
            Reconstructed values, or a (values, variances) pair.

        Raises:
            ValueError: Coordinates are invalid or differ in number.
        """
        check_is_fitted(self, ["components_", "scores_"])
        i = _cell_index(rows, "rows", self.scores_.shape[0])
        j = _cell_index(columns, "columns", self.components_.shape[1])
        if i.shape != j.shape:
            msg = "rows and columns must have the same length"
            raise ValueError(msg)
        values = np.empty(i.size, dtype=np.float64)
        variances = np.empty(i.size if return_variance else 0, dtype=np.float64)
        for start in range(0, i.size, _CELL_BLOCK):
            part = slice(start, start + _CELL_BLOCK)
            s, w = self.scores_[i[part]], self.components_[:, j[part]].T
            values[part] = np.einsum("nk,nk->n", s, w) + self.mean_[j[part]]
            if return_variance:
                variances[part] = self._cell_variance(i[part], j[part])
        return (values, variances) if return_variance else values

    def _cell_variance(self, rows: IndexArray, columns: IndexArray) -> Float64Array:
        """Return the posterior variance of the reconstruction of checked cells."""
        raise NotImplementedError

    def predict_new_cells(  # noqa: PLR0913 - observation metadata and output controls
        self,
        X: object,
        rows: object,
        columns: object,
        *,
        mask: object | None = None,
        return_variance: bool = False,
        variance_kind: Literal["signal", "observation"] = "signal",
    ) -> Float64Array | tuple[Float64Array, Float64Array]:
        """Predict chosen cells of new rows under the fitted factor posterior.

        Rows are conditioned on their observed input features. To validate a
        cell prediction, withhold that cell (and its encoded variable block)
        from ``X`` or ``mask`` first. Training ``predict_cells`` instead uses
        the joint training score posterior and can give different answers.

        Args:
            X: Samples x features observations in the fitted feature order.
            rows: Integer row indices in X, one per requested cell.
            columns: Integer feature indices paired with rows.
            mask: Optional aligned observation mask, as in transform.
            return_variance: Return approximate posterior variances as well.
            variance_kind: ``"signal"`` for reconstructed latent values, or
                ``"observation"`` to add fitted observation noise.

        Returns:
            One mean per requested cell, or a pair of means and variances.
            Order and duplicate requests are preserved. Arrays are owned and
            their combined storage is checked against max_dense_bytes. Work
            proceeds in bounded blocks without a full reconstructed table.

        Raises:
            ValueError: Indices, variance kind, observations or output budget
                are invalid.
        """
        if variance_kind not in {"signal", "observation"}:
            msg = "variance_kind must be 'signal' or 'observation'"
            raise ValueError(msg)
        data = self._projection_input(X, mask)
        i = _cell_index(rows, "rows", data.shape[0])
        j = _cell_index(columns, "columns", data.shape[1])
        if i.shape != j.shape:
            msg = "rows and columns must have the same length"
            raise ValueError(msg)
        check_dense_output_budget(
            (i.size, 1),
            resolve_max_dense_bytes(self.max_dense_bytes),
            arrays=2 if return_variance else 1,
            operation="New-row cell prediction outputs",
        )
        values = np.empty(i.size, dtype=np.float64)
        variances = np.empty(i.size if return_variance else 0, dtype=np.float64)
        rank = self.components_.shape[0]
        block = min(_CELL_BLOCK, max(1, _MOMENT_BLOCK // max(1, rank * rank)))
        if not sp.issparse(data):
            block = min(block, max(1, _MOMENT_BLOCK // data.shape[1]))
        for start in range(0, i.size, block):
            part = slice(start, start + block)
            unique, inverse = np.unique(i[part], return_inverse=True)
            means, covariance = self._project_validated(
                data[unique], covariance=return_variance, max_dense_bytes=None
            )
            scores = means[inverse]
            weights = self.components_[:, j[part]].T
            values[part] = np.einsum("nk,nk->n", scores, weights) + self.mean_[j[part]]
            if return_variance:
                variances[part] = self._conditional_cell_variance(
                    scores, cast("Float64Array", covariance)[inverse], j[part]
                )
                if variance_kind == "observation":
                    variances[part] += self.noise_variance_
        return (values, variances) if return_variance else values

    def _project_validated(
        self, data: Matrix, *, covariance: bool, max_dense_bytes: int | None
    ) -> tuple[Float64Array, Float64Array | None]:
        """Project already validated observations with the chosen output limit."""
        raise NotImplementedError

    def _conditional_cell_variance(
        self, scores: Float64Array, covariance: Float64Array, columns: IndexArray
    ) -> Float64Array:
        """Contract conditional score and fitted loading moments for chosen cells."""
        raise NotImplementedError

    def get_covariance(self) -> Float64Array:
        """Return the feature covariance of the fitted model.

        This is ``components_.T @ components_ + noise_variance_ * I``, the
        covariance used by ``score_samples``. It treats the loading means as
        exact.

        Returns:
            Dense array of shape (n_features, n_features).
        """
        covariance = self._feature_square("Model covariance")
        np.matmul(self.components_.T, self.components_, out=covariance)
        covariance.flat[:: covariance.shape[0] + 1] += self.noise_variance_
        return covariance

    def get_precision(self) -> Float64Array:
        """Return the inverse of ``get_covariance``.

        It is computed from a system of size n_components, not n_features.

        Returns:
            Dense array of shape (n_features, n_features).
        """
        precision = self._feature_square("Model precision")
        loadings = self.components_
        inner = loadings @ loadings.T
        inner.flat[:: inner.shape[0] + 1] += self.noise_variance_
        half = solve_triangular(np.linalg.cholesky(inner), loadings, lower=True)
        np.matmul(half.T, -half, out=precision)
        precision.flat[:: precision.shape[0] + 1] += 1.0
        precision /= self.noise_variance_
        return precision

    def _feature_square(self, operation: str) -> Float64Array:
        check_is_fitted(self, ["components_", "noise_variance_"])
        size = self.components_.shape[1]
        check_dense_output_budget(
            (size, size),
            resolve_max_dense_bytes(self.max_dense_bytes),
            operation=operation,
        )
        return np.empty((size, size), dtype=np.float64)

    def score_samples(self, X: object, *, mask: object | None = None) -> Float64Array:
        """Return observed-row plug-in Gaussian log densities; empty rows give 0.

        Empty scoring tables are rejected; returned row storage is budgeted.
        """
        data = self._projection_input(X, mask)
        check_dense_output_budget(
            (data.shape[0], 1),
            resolve_max_dense_bytes(self.max_dense_bytes),
            operation="Row log-density output",
        )
        return self._row_densities(data)

    def _row_densities(self, data: Matrix) -> Float64Array:
        """Evaluate a scoring table without imposing a temporary-memory limit.

        Returns:
            A fresh row log-density vector.

        Raises:
            ValueError: The entire scoring table has no observations.
        """
        values, count = row_log_likelihood(
            data, self.components_.T, self.mean_, self.noise_variance_
        )
        if not count:
            msg = "X has no observed entries to score"
            raise ValueError(msg)
        return values

    def score(
        self,
        X: object,
        y: object = None,  # noqa: ARG002 - unsupervised estimator protocol
        *,
        sample_weight: object | None = None,
        mask: object | None = None,
    ) -> float:
        """Average row marginal log densities with optional scoring-only weights.

        This is distinct from the variational objective and cellwise capacity
        CV. Entry masks are separate from one-dimensional row weights.

        Returns:
            The weighted mean row log density.

        Raises:
            ValueError: Scoring weights are invalid or no entries are observed.
        """
        values = self._row_densities(self._projection_input(X, mask))
        weights = None
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=np.float64)
            if (
                weights.shape != values.shape
                or not np.all(np.isfinite(weights))
                or np.any(weights < 0)
                or not np.any(weights > 0)
            ):
                msg = (
                    "sample_weight must be finite, nonnegative, "
                    "one per row, with a positive sum"
                )
                raise ValueError(msg)
            positive = weights > 0
            values = values[positive]
            weights = weights[positive]
            weights /= np.max(weights)
        return float(np.average(values, weights=weights))

    def effective_rank(self, threshold: float = 0.01) -> int:
        """Count returned components above the reconstruction-energy share.

        Returns:
            Number of components exceeding the threshold.
        """
        check_is_fitted(self, ["component_relevance_"])
        return int(np.count_nonzero(self.component_relevance_ > threshold))


def _cell_index(index: object, name: str, size: int) -> IndexArray:
    """Check one list of integer cell coordinates.

    Returns:
        The coordinates as 64-bit integers.

    Raises:
        ValueError: Coordinates are not a vector of integers within range.
    """
    array = np.asarray(cast("list[int]", index))
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        msg = f"{name} must be a one-dimensional sequence of integers"
        raise ValueError(msg)
    if array.size and (array.min() < 0 or array.max() >= size):
        msg = f"{name} must be between 0 and {size - 1}"
        raise ValueError(msg)
    return cast("IndexArray", array.astype(np.int64))
