"""Missing-aware preprocessing utilities with scikit-learn-like APIs."""

from __future__ import annotations

# ruff: noqa: D107, DOC201, DOC501, TRY003, EM101, EM102, TC003
import warnings as _warnings_mod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import pairwise
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal, Protocol, Self, TypedDict, cast

import numpy as np
import scipy.sparse as sp
from sklearn.utils import Tags  # type: ignore[import-untyped]  # noqa: TC002 - runtime annotation resolution

from ._sparsity import like_input, to_csr
from ._types import (
    BoolArray,
    CsrOutput,
    EncodedArray,
    Float64Array,
    IndexArray,
    InputArray,
    ObjectArray,
    SparseIndexArray,
    SparseInput,
)

if TYPE_CHECKING:
    import numpy.typing as npt

from ._encoding_checks import detect_one_hot_blocks, encoding_warnings
from ._missingness_checks import mcar_screen, missingness_summary, scale_warnings
from ._preprocessing_state import PreprocessorState
from .encoding import EncodedVariable, EncodingSchema
from .masking import ObservationMasker

__all__ = [
    "AutoEncoder",
    "DataReport",
    "MissingAwareLogRatioTransformer",
    "MissingAwareLogTransformer",
    "MissingAwareMinMaxScaler",
    "MissingAwareOneHotEncoder",
    "MissingAwareOrdinalEncoder",
    "MissingAwarePowerTransformer",
    "MissingAwareSparseOneHotEncoder",
    "MissingAwareStandardScaler",
    "MissingAwareWinsorizer",
    "ObservationMasker",
    "check_data",
]

_BOOLEANS = (bool, np.bool_)

Mask = BoolArray
ArrayLike = InputArray | SparseInput

_SCALER_MOMENT_CHUNK_ENTRIES = 65_536


def _to_csr(x: ArrayLike, *, copy: bool = False) -> sp.csr_array:
    return to_csr(x, copy=copy)


def _to_csc(x: ArrayLike) -> sp.csc_array:
    return sp.csc_array(cast("sp.csr_array", x))


def _is_sparse(x: object) -> bool:
    return sp.issparse(x)


def _ensure_mask(x: InputArray, mask: Mask | None) -> Mask:
    """Return a boolean mask where True marks observed entries."""
    finite: npt.NDArray[np.bool_]
    if np.issubdtype(x.dtype, np.number):
        finite = ~np.isnan(x.astype(float))
    else:
        finite = ~np.not_equal(x, x)
    if mask is None:
        return finite
    observed = np.asarray(mask, dtype=bool)
    if observed.shape != x.shape:
        msg = f"mask shape {observed.shape} does not match data shape {x.shape}"
        raise ValueError(msg)
    combined: npt.NDArray[np.bool_] = observed & finite
    return combined


def _declared_levels(levels: Sequence[object]) -> list[object]:
    values = list(levels)
    array = np.asarray(values, dtype=object)
    if (
        not values
        or len(_safe_unique(array)) != len(values)
        or np.any(~_ensure_mask(array[:, None], None))
    ):
        msg = "declared levels must be nonempty, unique and nonmissing"
        raise ValueError(msg)
    return values


def _is_number(value: object) -> bool:
    """Return whether an object is a real number, not a truth value or duration."""
    return isinstance(value, (Real, Decimal)) and not isinstance(
        value, (*_BOOLEANS, np.timedelta64)
    )


def _category_values(values: InputArray, column: int) -> InputArray:
    """Return one column's observed categories as floats or as text objects."""
    if values.dtype.kind in "biuf":
        return np.asarray(values, dtype=float)
    if all(isinstance(value, str) for value in values):
        return np.asarray(values, dtype=object)
    if all(_is_number(value) or isinstance(value, _BOOLEANS) for value in values):
        return np.asarray(values, dtype=float)
    raise ValueError(f"column {column} must hold only numbers or only text")


def _sparse_col_counts(mat: sp.csc_array) -> SparseIndexArray:
    """Return nonzero counts per column for a CSC matrix."""
    return np.diff(mat.indptr)


def _sparse_safe_min(mat: sp.csc_array, counts: SparseIndexArray) -> Float64Array:
    mins = np.full(mat.shape[1], np.nan, dtype=float)
    if mat.nnz:
        for j in range(mat.shape[1]):
            if counts[j] == 0:
                continue
            col = mat[:, [j]]
            mins[j] = float(col.data.min()) if col.data.size else np.nan
    return mins


def _sparse_safe_max(mat: sp.csc_array, counts: SparseIndexArray) -> Float64Array:
    maxs = np.full(mat.shape[1], np.nan, dtype=float)
    if mat.nnz:
        for j in range(mat.shape[1]):
            if counts[j] == 0:
                continue
            col = mat[:, [j]]
            maxs[j] = float(col.data.max()) if col.data.size else np.nan
    return maxs


def _observed_mean_var(values: npt.NDArray[np.float64]) -> tuple[float, float]:
    """Compute centered moments, detecting exact constants before reduction.

    Missing observations must be excluded by the caller. No absolute numerical
    tolerance distinguishes constant from nonconstant observed values.

    Returns:
        Mean and population variance, or two NaNs for an empty column.
    """
    if values.size == 0:
        return np.nan, np.nan
    first = float(values[0])
    if np.all(values == first):
        return first, 0.0
    return float(np.mean(values)), float(np.var(values))


def _sparse_mean_var(mat: sp.csc_array) -> tuple[Float64Array, Float64Array]:  # noqa: PLR0914
    """Compute centered moments of stored observations in bounded chunks.

    Unstored entries are missing; stored numeric zeros remain observed. Shift
    each column by its first value before computing centered moments, avoiding
    raw-moment cancellation and roundoff variance for exactly constant columns.
    Temporary entry arrays are bounded by the chunk target or one oversized
    observed column; indexing metadata and outputs scale with feature count.

    Returns:
        Tuple of ``(means, variances)`` per column.
    """
    means = np.full(mat.shape[1], np.nan, dtype=float)
    vars_ = np.full(mat.shape[1], np.nan, dtype=float)
    counts = np.diff(mat.indptr)
    columns = np.flatnonzero(counts)
    starts = mat.indptr[columns]
    ends = mat.indptr[columns + 1]
    first = 0
    while first < columns.size:
        start = int(starts[first])
        last = max(
            first + 1,
            int(
                np.searchsorted(
                    ends, start + _SCALER_MOMENT_CHUNK_ENTRIES, side="right"
                )
            ),
        )
        selected = columns[first:last]
        local_counts = counts[selected]
        offsets = starts[first:last] - start
        values = np.asarray(mat.data[start : int(ends[last - 1])], dtype=np.float64)
        anchors = values[offsets]
        with np.errstate(over="ignore", invalid="ignore"):
            centered = values - np.repeat(anchors, local_counts)
            mean_offsets = np.add.reduceat(centered, offsets) / local_counts
            means[selected] = anchors + mean_offsets
            centered -= np.repeat(mean_offsets, local_counts)
            np.square(centered, out=centered)
            vars_[selected] = np.add.reduceat(centered, offsets) / local_counts
        # Opposite-sign finite extremes can overflow the shift or its sum.
        # Reuse dense moments only for affected columns, preserving the existing
        # nonfinite-scale fallback without slowing ordinary sparse columns.
        for position in np.flatnonzero(~np.isfinite(mean_offsets)):
            lo = offsets[position]
            hi = lo + local_counts[position]
            means[selected[position]], vars_[selected[position]] = _observed_mean_var(
                values[lo:hi]
            )
        first = last
    return means, vars_


def _safe_unique(values: InputArray) -> list[object]:
    """Return ordered unique values preserving first occurrence."""
    uniq: list[object] = []
    seen: set[object] = set()
    for v in values:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


class MissingAwareOneHotEncoder(PreprocessorState):
    """One-hot encode categorical columns while respecting missing values.

    Args:
        handle_unknown: ``"ignore"`` encodes unseen categories as all zeros;
            ``"raise"`` raises.
        mean_center: Subtract each output column's observed mean.
        dtype: Output dtype.
        binary: ``"single"`` codes a two-level variable as one indicator for
            its second level (a reference-level drop); ``"both"`` codes it
            with one indicator per level, like every other variable. The
            v1/EHS analyses one-hot encoded both levels.
        drop: ``"first"`` drops the indicator of each variable's first
            category in ``categories_`` (the first level seen), for every
            variable with at least two levels, so a complete block no longer
            sums to one; ``None`` (default) keeps every level.
            ``inverse_transform`` restores the dropped level as one minus the
            sum of the others.
        block_weighting: ``"equal_variance"`` scales each variable's block so
            its total observed variance at fit time is one, so every variable
            contributes comparable variance whatever its number of levels;
            ``"none"`` (default) leaves the indicators unscaled. The weights
            are in ``block_weights_`` and are undone by ``inverse_transform``.
        categories: Optional externally declared category order per column;
            ``None`` entries infer levels from training observations only.

    After fitting, ``feature_groups_`` gives the input column of every
    output column and ``feature_kinds_`` the kind of every input column, so
    model selection can hold out whole variables.
    ``encoding_schema_`` also records category order, reference drop, fitted
    means and weights for categorical decoding and scoring. Centering
    is fitted once; transforming new data retains those means.


    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwareOneHotEncoder
        >>> values = np.array([[0.0], [1.0], [np.nan], [0.0]])
        >>> transformed = MissingAwareOneHotEncoder().fit_transform(values)
        >>> transformed.shape[0]
        4
    """

    _numeric_input = False

    block_weights_: Float64Array | None
    categories_: list[list[object]]
    feature_names_out_: list[str]
    feature_groups_: IndexArray | None
    feature_kinds_: list[str]
    column_means_: EncodedArray | None
    encoding_schema_: EncodingSchema | None
    n_features_in_: int | None
    _output_widths: list[int]

    def __init__(  # noqa: PLR0913
        self,
        *,
        handle_unknown: Literal["ignore", "raise"] = "ignore",
        mean_center: bool = False,
        dtype: type = float,
        binary: Literal["single", "both"] = "single",
        drop: Literal["first"] | None = None,
        block_weighting: Literal["none", "equal_variance"] = "none",
        categories: Sequence[Sequence[object] | None] | None = None,
    ) -> None:
        self.handle_unknown = handle_unknown
        self.mean_center = mean_center
        self.dtype = dtype
        self.binary = binary
        self.drop = drop
        self.block_weighting = block_weighting
        self.categories = categories

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwareOneHotEncoder:
        """Learn preprocessing state from observed training entries.

        Args:
            x: Samples-by-features training table. NaNs are missing; sparse
                support follows this transformer's documented storage convention.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional dense observation mask; True denotes observed data.
                Sparse paths reject an extra mask.

        Returns:
            This fitted transformer. Inference reuses its training state.
        """
        with self._fitting():
            x = cast("InputArray", self._validate_input(x, mask, reset=True))
            if self.binary not in {"single", "both"}:
                msg = f"binary must be 'single' or 'both', got {self.binary!r}"
                raise ValueError(msg)
            if self.drop not in {None, "first"}:
                msg = f"drop must be None or 'first', got {self.drop!r}"
                raise ValueError(msg)
            if self.block_weighting not in {"none", "equal_variance"}:
                msg = (
                    "block_weighting must be 'none' or 'equal_variance', "
                    f"got {self.block_weighting!r}"
                )
                raise ValueError(msg)
            x_arr = np.asarray(x)
            obs_mask = _ensure_mask(x_arr, mask)
            n_features = x_arr.shape[1]
            if self.categories is not None and len(self.categories) != n_features:
                msg = "categories must have one entry per input column"
                raise ValueError(msg)
            self.categories_ = []
            self.feature_names_out_ = []
            self._output_widths = []

            for j in range(n_features):
                col_obs = obs_mask[:, j]
                observed_vals = x_arr[col_obs, j]
                declared = None if self.categories is None else self.categories[j]
                cats = (
                    _safe_unique(observed_vals)
                    if declared is None
                    else _declared_levels(declared)
                )
                self.categories_.append(cats)
                kept = cats[self._first_kept(len(cats)) :]
                self.feature_names_out_.extend(f"col{j}_{c}" for c in kept)
                self._output_widths.append(len(kept))

            self.column_means_ = None
            self.n_features_in_ = n_features
            self.feature_groups_ = np.repeat(np.arange(n_features), self._output_widths)
            self.feature_kinds_ = ["categorical"] * n_features
            self.block_weights_ = np.ones(n_features, dtype=float)
            means: list[float] = []
            for j in range(n_features):
                block, _names, block_means = self._transform_single(x_arr, obs_mask, j)
                means.extend(block_means.tolist())
                if self.block_weighting == "equal_variance":
                    with np.errstate(invalid="ignore"), _warnings_mod.catch_warnings():
                        _warnings_mod.simplefilter("ignore", RuntimeWarning)
                        total = float(np.nansum(np.nanvar(block, axis=0)))
                    if total > 0.0:
                        self.block_weights_[j] = 1.0 / np.sqrt(total)
            if self.mean_center:
                self.column_means_ = np.array(means, dtype=self.dtype)
            self.encoding_schema_ = self._encoding_schema()
            return self

    def _encoding_schema(self) -> EncodingSchema:
        variables = []
        start = 0
        for j, (cats, width) in enumerate(
            zip(self.categories_, self._output_widths, strict=True)
        ):
            stop = start + width
            offset = (
                tuple(float(np.real(v)) for v in self.column_means_[start:stop])
                if self.column_means_ is not None
                else (0.0,) * width
            )
            variables.append(
                EncodedVariable(
                    kind="categorical",
                    columns=tuple(range(start, stop)),
                    categories=tuple(cats),
                    reference=0 if self._first_kept(len(cats)) else None,
                    offset=offset,
                    weight=float(self.block_weights_[j])
                    if self.block_weights_ is not None
                    else 1.0,
                )
            )
            start = stop
        return EncodingSchema(tuple(variables))

    def _output_feature_names(self, input_features: ObjectArray) -> ObjectArray:
        return np.asarray(
            [
                f"{name}_{category}"
                for name, categories, width in zip(
                    input_features, self.categories_, self._output_widths, strict=True
                )
                for category in (categories[-width:] if width else [])
            ],
            dtype=object,
        )

    def _center_block(self, block: EncodedArray, j: int) -> EncodedArray:
        means: EncodedArray = np.zeros(block.shape[1], dtype=self.dtype)
        if self.mean_center:
            if self.column_means_ is None:
                with np.errstate(invalid="ignore"):
                    means = np.nanmean(cast("Float64Array", block), axis=0)
            else:
                start = sum(self._output_widths[:j])
                means = self.column_means_[start : start + block.shape[1]]
            block -= means
            block[~np.isfinite(cast("Float64Array", block))] = np.nan
        return means

    def _first_kept(self, n_cats: int) -> int:
        """Return the index of the first level that gets an indicator."""
        if n_cats == 2 and self.binary == "single":
            return 1
        return 1 if self.drop == "first" and n_cats >= 2 else 0

    def _transform_single(
        self, x: InputArray, mask: Mask, j: int
    ) -> tuple[EncodedArray, list[str], EncodedArray]:
        cats = self.categories_[j]
        n_cats = len(cats)
        if n_cats == 0:
            empty: EncodedArray = np.zeros((x.shape[0], 0), dtype=self.dtype)
            return empty, [], np.zeros(0, dtype=self.dtype)

        col_mask = np.asarray(mask[:, j], dtype=bool)
        col_vals = x[:, j]

        if n_cats == 2 and self._first_kept(n_cats) == 1:
            return self._transform_binary(col_vals, col_mask, cats, j)
        return self._transform_multicat(col_vals, col_mask, cats, j)

    def _transform_binary(
        self,
        col_vals: InputArray,
        col_mask: BoolArray,
        cats: list[object],
        j: int,
    ) -> tuple[EncodedArray, list[str], EncodedArray]:
        out: EncodedArray = np.zeros((col_vals.shape[0], 1), dtype=self.dtype)
        if not np.all(col_mask):
            out[~col_mask, :] = np.nan

        if np.any(col_mask):
            cat0, cat1 = cats[0], cats[1]
            obs_rows = np.nonzero(col_mask)[0]
            observed_vals = col_vals[col_mask]
            for row_idx, val in zip(obs_rows, observed_vals, strict=False):
                if val == cat1:
                    out[row_idx, 0] = 1.0
                elif val == cat0:
                    out[row_idx, 0] = 0.0
                else:
                    if self.handle_unknown == "raise":
                        raise ValueError(
                            f"Unknown category {val!r} in binary column {j}"
                        )
                    out[row_idx, 0] = 0.0

        means = self._center_block(out, j)
        names = [f"col{j}_{cats[1]}"]
        return out, names, means

    def _transform_multicat(
        self,
        col_vals: InputArray,
        col_mask: BoolArray,
        cats: list[object],
        j: int,
    ) -> tuple[EncodedArray, list[str], EncodedArray]:
        n_cats = len(cats)
        out: EncodedArray = np.zeros((col_vals.shape[0], n_cats), dtype=self.dtype)
        if not np.all(col_mask):
            out[~col_mask, :] = np.nan

        if np.any(col_mask):
            cat_to_idx = {cat: idx for idx, cat in enumerate(cats)}
            observed_vals = col_vals[col_mask]
            idxs = np.fromiter(
                (cat_to_idx.get(val, -1) for val in observed_vals),
                dtype=int,
                count=observed_vals.size,
            )
            if self.handle_unknown == "raise" and np.any(idxs < 0):
                bad_val = observed_vals[idxs < 0][0]
                raise ValueError(f"Unknown category {bad_val!r} in column {j}")
            valid = idxs >= 0
            if np.any(valid):
                obs_rows = np.nonzero(col_mask)[0]
                out[obs_rows[valid], idxs[valid]] = 1.0

        first = self._first_kept(n_cats)
        out = out[:, first:]
        means = self._center_block(out, j)
        names = [f"col{j}_{c}" for c in cats[first:]]
        return out, names, means

    def transform(self, x: object, mask: Mask | None = None) -> InputArray:
        """Apply the fitted preprocessing state without estimating it again.

        Args:
            x: New rows with the fitted input feature count and order.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Transformed rows; missing observations remain missing in the
            transformer's dense or sparse output representation.
        """
        self._check_fitted()
        x = cast("InputArray", self._validate_input(x, mask, reset=False))
        if self.n_features_in_ is None:
            raise RuntimeError("Encoder not fitted")
        x_arr = np.asarray(x)
        obs_mask = _ensure_mask(x_arr, mask)
        parts: list[EncodedArray] = []
        for j in range(self.n_features_in_):
            block, _block_names, _means = self._transform_single(x_arr, obs_mask, j)
            if self.block_weights_ is not None:
                block *= self.block_weights_[j]
            parts.append(block)
        return (
            np.concatenate(parts, axis=1)
            if parts
            else np.empty((x_arr.shape[0], 0), dtype=self.dtype)
        )

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> InputArray | CsrOutput:
        """Fit on the training table and return its transformed representation.

        Args:
            x: Samples-by-features training table.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Transformed training data, with missing observations preserved.
        """
        return self.fit(x, y, mask=mask).transform(x, mask)

    def inverse_transform(self, z: object, mask: Mask | None = None) -> InputArray:
        """Map transformed rows back using the fitted preprocessing state.

        Args:
            z: Rows with the fitted transformed feature count and order.
            mask: Optional observation mask matching the encoded representation.

        Returns:
            Decoded rows in the original feature layout. Lossy encodings need
            not reproduce the original input exactly.
        """
        self._check_fitted()
        z = cast(
            "InputArray",
            self._validate_inverse(
                z,
                mask,
                width=sum(self._output_widths),
                mask_widths=self._output_widths,
            ),
        )
        if self.n_features_in_ is None:
            raise RuntimeError("Encoder not fitted")
        z_arr = cast("EncodedArray", np.asarray(z))
        obs_mask = None
        if mask is not None:
            obs_mask = np.asarray(mask, dtype=bool)
        out_cols: list[InputArray] = []
        col_start = 0
        mean_idx = 0
        for j, cats in enumerate(self.categories_):
            n_cats = len(cats)
            width = self._output_widths[j] if j < len(self._output_widths) else n_cats
            if n_cats == 0:
                out_cols.append(np.full(z_arr.shape[0], np.nan))
                continue
            block: EncodedArray = np.array(
                z_arr[:, col_start : col_start + width], dtype=self.dtype, copy=True
            )
            if self.block_weights_ is not None:
                block /= self.block_weights_[j]
            if self.mean_center and self.column_means_ is not None:
                means = self.column_means_[mean_idx : mean_idx + width]
                block += means
            col_vals = np.full(z_arr.shape[0], np.nan, dtype=object)
            if n_cats == 2 and width == 1:
                self._decode_binary(block, col_vals, cats, obs_mask, j)
            else:
                if width == n_cats - 1:
                    reference = 1.0 - np.sum(block, axis=1, keepdims=True)
                    block = cast("EncodedArray", np.hstack([reference, block]))
                self._decode_multicat(block, col_vals, cats, obs_mask, j)
            out_cols.append(col_vals.astype(object))
            col_start += width
            mean_idx += width
        return np.column_stack(out_cols)

    @staticmethod
    def _decode_binary(
        block: EncodedArray,
        col_vals: ObjectArray,
        cats: list[object],
        obs_mask: BoolArray | None,
        j: int,
    ) -> None:
        cat0, cat1 = cats[0], cats[1]
        for i in range(block.shape[0]):
            if obs_mask is not None and not obs_mask[i, j]:
                col_vals[i] = np.nan
                continue
            val = block[i, 0]
            if np.isnan(val):
                col_vals[i] = np.nan
            elif val >= 0.5:
                col_vals[i] = cat1
            else:
                col_vals[i] = cat0

    def _decode_multicat(
        self,
        block: EncodedArray,
        col_vals: ObjectArray,
        cats: list[object],
        obs_mask: BoolArray | None,
        j: int,
    ) -> None:
        for i in range(block.shape[0]):
            if obs_mask is not None and not obs_mask[i, j]:
                col_vals[i] = np.nan
                continue
            row = block[i, :]
            if np.all(np.isnan(cast("Float64Array", row))):
                col_vals[i] = np.nan
                continue
            idx = int(np.nanargmax(row))
            if np.allclose(row, 0.0) and self.handle_unknown == "ignore":
                col_vals[i] = np.nan
            else:
                col_vals[i] = cats[idx]


class _BaseScaler(PreprocessorState):
    n_features_in_: int | None

    def fit(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> _BaseScaler:
        raise NotImplementedError

    def transform(
        self, x: object, mask: Mask | None = None
    ) -> Float64Array | CsrOutput:
        raise NotImplementedError

    def inverse_transform(
        self, z: object, mask: Mask | None = None
    ) -> Float64Array | CsrOutput:
        raise NotImplementedError

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> Float64Array | CsrOutput:
        return self.fit(x, y, mask=mask).transform(x, mask)


class MissingAwareSparseOneHotEncoder(PreprocessorState):
    """Encode categorical columns into sparse indicator blocks.

    CSR/CSC/COO input stores observations explicitly, including zeros; absent
    entries and stored NaNs are missing. Dense input treats every non-NaN
    value as observed, including zero, and may hold text columns; SciPy sparse
    matrices store only numbers. Each column must hold either numbers or text.
    Each input column has its own sorted
    category block, with no reference drop. ``categories_`` retains the flat
    output-column category list; ``feature_groups_`` maps each output column
    to its input variable. Missing/ignored unknown values have no stored
    indicator. Centering adjusts stored indicators without densifying.
    ``inverse_transform`` returns a CSR matrix when all categories are numbers,
    and otherwise an object array with NaN for missing cells.

    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwareSparseOneHotEncoder
        >>> values = np.array([[0.0], [1.0], [np.nan], [0.0]])
        >>> transformed = MissingAwareSparseOneHotEncoder().fit_transform(values)
        >>> transformed.shape[0]
        4
        >>> text = np.array([["red"], [None], ["blue"]], dtype=object)
        >>> encoder = MissingAwareSparseOneHotEncoder()
        >>> encoder.inverse_transform(encoder.fit_transform(text)).tolist()
        [['red'], [nan], ['blue']]
    """

    _accept_sparse = True
    _numeric_input = False

    categories_: list[object]
    feature_names_out_: list[str]
    feature_groups_: IndexArray | None
    feature_kinds_: list[str]
    column_means_: InputArray | None
    n_features_in_: int | None
    _output_width: int

    def __init__(
        self,
        *,
        handle_unknown: Literal["ignore", "raise"] = "ignore",
        mean_center: bool = False,
        dtype: type = float,
    ) -> None:
        self.handle_unknown = handle_unknown
        self.mean_center = mean_center
        self.dtype = dtype

    @staticmethod
    def _observed_columns(
        x: ArrayLike,
    ) -> Iterator[tuple[SparseIndexArray, InputArray]]:
        """Yield each column's observed rows and values, as floats or text."""
        if sp.issparse(x):
            columns = _to_csc(x)
            for start, stop in pairwise(columns.indptr):
                values = np.asarray(columns.data[start:stop], dtype=float)
                yield columns.indices[start:stop], values
            return
        table = np.asarray(x)
        for j in range(table.shape[1]):
            column = table[:, j]
            observed = _ensure_mask(column, None)
            if column.dtype.kind == "O":
                observed &= np.array([value is not None for value in column])
            rows = np.flatnonzero(observed)
            yield rows, _category_values(column[rows], j)

    def _output_feature_names(self, input_features: ObjectArray) -> ObjectArray:
        groups = self.feature_groups_
        if groups is None:
            # Compatible older sparse encoders had one original variable.
            if len(input_features) != 1:
                msg = "multi-column sparse encoding needs fitted feature_groups_"
                raise ValueError(msg)
            groups = np.zeros(len(self.categories_), dtype=int)
        return np.asarray(
            [
                f"{input_features[group]}_{category}"
                for group, category in zip(groups, self.categories_, strict=True)
            ],
            dtype=object,
        )

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwareSparseOneHotEncoder:
        """Learn preprocessing state from observed training entries.

        Args:
            x: Samples-by-features training table. NaNs are missing; sparse
                support follows this transformer's documented storage convention.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Must be None; this encoder infers observations from dense
                NaNs or sparse stored entries.

        Returns:
            This fitted transformer. Inference reuses its training state.
        """
        with self._fitting():
            x = self._validate_input(x, mask, reset=True)
            if mask is not None:
                msg = "mask must be None for sparse one-hot encoder"
                raise ValueError(msg)
            if self.handle_unknown not in {"ignore", "raise"}:
                msg = "handle_unknown must be 'ignore' or 'raise'"
                raise ValueError(msg)
            n_rows, n_columns = cast("InputArray", x).shape
            self.categories_ = []
            self.feature_names_out_ = []
            widths = []
            means = []
            for j, (_, values) in enumerate(self._observed_columns(x)):
                if not values.size:
                    widths.append(0)
                    continue
                cats, counts = np.unique(values, return_counts=True)
                categories = cats.tolist()
                self.categories_.extend(categories)
                self.feature_names_out_.extend(f"col{j}_{c}" for c in categories)
                widths.append(len(categories))
                means.extend((counts / float(n_rows)).tolist())
            self.column_means_ = np.asarray(means, dtype=self.dtype)
            self.n_features_in_ = n_columns
            self._output_width = len(self.categories_)
            self.feature_groups_ = np.repeat(np.arange(self.n_features_in_), widths)
            self.feature_kinds_ = ["categorical"] * self.n_features_in_
            return self

    def transform(self, x: object, mask: Mask | None = None) -> CsrOutput:
        """Apply the fitted preprocessing state without estimating it again.

        Args:
            x: New rows with the fitted input feature count and order.
            mask: Must be None, as in ``fit``.

        Returns:
            Transformed rows; missing observations remain missing in the
            transformer's dense or sparse output representation.
        """
        self._check_fitted()
        source = x
        x = self._validate_input(x, mask, reset=False)
        if mask is not None:
            msg = "mask must be None for sparse one-hot encoder"
            raise ValueError(msg)
        return like_input(self._transform_multicat_sparse(x), source)

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> CsrOutput:
        """Fit on the training table and return its transformed representation.

        Args:
            x: Samples-by-features training table.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Must be None, as in ``fit``.

        Returns:
            Transformed training data, with missing observations preserved.
        """
        return self.fit(x, y, mask=mask).transform(x, mask=mask)

    def inverse_transform(
        self, z: object, mask: Mask | None = None
    ) -> CsrOutput | ObjectArray:
        """Map transformed rows back using the fitted preprocessing state.

        Args:
            z: Rows with the fitted transformed feature count and order.
            mask: Must be None; sparse indicator storage determines observations.

        Returns:
            Decoded rows in the original feature layout: a CSR matrix when all
            categories are numbers, otherwise an object array with NaN for
            missing cells.
        """
        self._check_fitted()
        source = z
        z = self._validate_inverse(z, mask, width=len(self.categories_))
        if mask is not None:
            msg = "mask must be None for sparse one-hot encoder"
            raise ValueError(msg)
        z_csr = _to_csr(z)
        decoded = self._inverse_multicat_sparse(z_csr, z_csr.shape[0])
        if isinstance(decoded, np.ndarray):
            return decoded
        return like_input(decoded, source)

    def _output_columns(
        self, values: InputArray, column: int, start: int, stop: int
    ) -> IndexArray:
        """Return each value's output column, or -1 for an unknown category."""
        lookup = {
            category: start + k
            for k, category in enumerate(self.categories_[start:stop])
        }
        if values.size > 64:
            # Look up each distinct value once.
            distinct, position = np.unique(values, return_inverse=True)
        else:
            distinct, position = values, None
        keys = distinct.tolist()
        found = [lookup.get(key, -1) for key in keys]
        if self.handle_unknown == "raise" and -1 in found:
            value = min(k for k, target in zip(keys, found, strict=True) if target < 0)
            msg = f"Unknown category {value!r} in sparse column {column}"
            raise ValueError(msg)
        targets = np.array(found, dtype=np.int64)
        return targets if position is None else targets[position]

    def _transform_multicat_sparse(self, x: ArrayLike) -> sp.csr_array:
        if self.feature_groups_ is None or self.n_features_in_ is None:
            raise RuntimeError("Encoder not fitted")
        widths = np.bincount(self.feature_groups_, minlength=self.n_features_in_)
        offsets = np.concatenate(([0], np.cumsum(widths))).tolist()
        rows: list[IndexArray] = [np.zeros(0, dtype=np.int64)]
        cols: list[IndexArray] = [np.zeros(0, dtype=np.int64)]
        for j, (observed, values) in enumerate(self._observed_columns(x)):
            if values.size:
                found = self._output_columns(values, j, offsets[j], offsets[j + 1])
                rows.append(np.asarray(observed[found >= 0], dtype=np.int64))
                cols.append(found[found >= 0])
        indices = (np.concatenate(rows), np.concatenate(cols))
        out: sp.csr_array = sp.csr_array(
            (np.ones(indices[0].size, dtype=self.dtype), indices),
            shape=(cast("InputArray", x).shape[0], len(self.categories_)),
        )
        if self.mean_center and self.column_means_ is not None and out.data.size:
            out.data -= self.column_means_[out.indices]
        return out

    def _inverse_binary_sparse(self, z_csr: sp.csr_array, n_rows: int) -> sp.csr_array:
        means = (
            cast("EncodedArray | None", self.column_means_)
            if self.mean_center
            else None
        )
        data_out: list[float] = []
        row_idx_out: list[int] = []
        for row in range(n_rows):
            start, end = z_csr.indptr[row], z_csr.indptr[row + 1]
            if end <= start:
                continue
            row_data = z_csr.data[start:end].copy()
            if means is not None:
                row_data += means[z_csr.indices[start:end]]
            cat_val = self.categories_[int(np.argmax(row_data))]
            row_idx_out.append(row)
            data_out.append(cast("float", cat_val))

        if not data_out:
            return sp.csr_array((n_rows, 1), dtype=self.dtype)

        cols_out = np.zeros(len(data_out), dtype=int)
        return sp.csr_array(
            (np.array(data_out, dtype=self.dtype), (np.array(row_idx_out), cols_out)),
            shape=(n_rows, 1),
        )

    def _inverse_multicat_sparse(
        self, z_csr: sp.csr_array, n_rows: int
    ) -> sp.csr_array | ObjectArray:
        if self.feature_groups_ is None or self.n_features_in_ is None:
            raise RuntimeError("Encoder not fitted")
        means = (
            cast("EncodedArray | None", self.column_means_)
            if self.mean_center
            else None
        )
        data_out: list[object] = []
        row_idx_out: list[int] = []
        col_idx_out: list[int] = []
        for row in range(n_rows):
            start, end = z_csr.indptr[row], z_csr.indptr[row + 1]
            indices = z_csr.indices[start:end]
            if not indices.size:
                continue
            values: EncodedArray = np.array(
                z_csr.data[start:end], dtype=self.dtype, copy=True
            )
            if means is not None:
                values += means[indices]
            groups = self.feature_groups_[indices]
            boundaries = np.concatenate((
                [0],
                np.flatnonzero(np.diff(groups)) + 1,
                [len(groups)],
            ))
            for first, last in pairwise(boundaries):
                chosen = first + int(np.argmax(values[first:last]))
                row_idx_out.append(row)
                col_idx_out.append(int(groups[first]))
                data_out.append(self.categories_[indices[chosen]])
        if any(isinstance(category, str) for category in self.categories_):
            table = np.full((n_rows, self.n_features_in_), np.nan, dtype=object)
            table[row_idx_out, col_idx_out] = data_out
            return table
        return sp.csr_array(
            (np.asarray(data_out, dtype=self.dtype), (row_idx_out, col_idx_out)),
            shape=(n_rows, self.n_features_in_),
        )


class MissingAwareStandardScaler(_BaseScaler):
    """Standardize continuous columns ignoring missing entries.

    Use every finite, nonzero computed standard deviation without an absolute
    near-zero cutoff. Exactly constant observed columns have zero variance and
    use a unit denominator. Zero or nonfinite computed deviations also use a
    unit denominator; wholly missing columns retain NaN moments.

    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwareStandardScaler
        >>> x = np.array([[1.0, 10.0], [3.0, np.nan], [5.0, 16.0]])
        >>> scaler = MissingAwareStandardScaler().fit(x)
        >>> scaler.mean_.tolist()
        [3.0, 13.0]
        >>> encoded = scaler.transform(x)
        >>> encoded.shape, encoded.dtype.name
        ((3, 2), 'float64')
        >>> bool(np.isnan(encoded[1, 1]))
        True
        >>> np.testing.assert_allclose(scaler.inverse_transform(encoded), x)
    """

    _accept_sparse = True

    mean_: Float64Array | None
    scale_: Float64Array | None
    var_: Float64Array | None

    def __init__(self) -> None:
        super().__init__()

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwareStandardScaler:
        """Learn preprocessing state from observed training entries.

        Args:
            x: Samples-by-features training table. NaNs are missing; sparse
                support follows this transformer's documented storage convention.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional dense observation mask; True denotes observed data.
                Sparse paths reject an extra mask.

        Returns:
            This fitted transformer. Inference reuses its training state.
        """
        with self._fitting():
            x = self._validate_input(x, mask, reset=True)
            if _is_sparse(x):
                x_csc = _to_csc(x)
                self.n_features_in_ = x_csc.shape[1]
                means, vars_ = _sparse_mean_var(x_csc)
            else:
                x_arr = np.asarray(x, dtype=float)
                obs_mask = _ensure_mask(x_arr, mask)
                self.n_features_in_ = x_arr.shape[1]
                means = np.zeros(self.n_features_in_)
                vars_ = np.zeros(self.n_features_in_)
                for j in range(self.n_features_in_):
                    col = x_arr[:, j]
                    col_obs = obs_mask[:, j]
                    if not np.any(col_obs):
                        means[j] = np.nan
                        vars_[j] = np.nan
                        continue
                    col_vals = col[col_obs]
                    means[j], vars_[j] = _observed_mean_var(col_vals)
            scales = np.sqrt(vars_)
            scales[~np.isfinite(scales)] = 1.0
            zero_mask = np.equal(scales, 0.0)
            scales[zero_mask] = 1.0
            self.mean_ = means
            self.var_ = vars_
            self.scale_ = scales
            return self

    def transform(
        self, x: object, mask: Mask | None = None
    ) -> Float64Array | CsrOutput:
        """Apply the fitted preprocessing state without estimating it again.

        Args:
            x: New rows with the fitted input feature count and order.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Transformed rows; missing observations remain missing in the
            transformer's dense or sparse output representation.
        """
        self._check_fitted()
        source = x
        x = self._validate_input(x, mask, reset=False)
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler not fitted")
        if _is_sparse(x):
            x_csr = _to_csr(x, copy=True)
            if x_csr.shape[1] != len(self.mean_):
                raise ValueError("Input feature count mismatch")
            data = x_csr.data
            cols = x_csr.indices
            data = (data - self.mean_[cols]) / self.scale_[cols]
            x_csr.data = data
            return like_input(x_csr, source)
        x_arr = np.asarray(x, dtype=float)
        obs_mask = _ensure_mask(x_arr, mask)
        z: Float64Array = (x_arr - self.mean_) / self.scale_
        z[~obs_mask] = np.nan
        return z

    def inverse_transform(
        self, z: object, mask: Mask | None = None
    ) -> Float64Array | CsrOutput:
        """Map transformed rows back using the fitted preprocessing state.

        Args:
            z: Rows with the fitted transformed feature count and order.
            mask: Optional observation mask matching the encoded representation.

        Returns:
            Decoded rows in the original feature layout. Lossy encodings need
            not reproduce the original input exactly.
        """
        self._check_fitted()
        source = z
        z = self._validate_inverse(z, mask, width=cast("int", self.n_features_in_))
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler not fitted")
        if _is_sparse(z):
            z_csr = _to_csr(z, copy=True)
            data = z_csr.data
            cols = z_csr.indices
            data = data * self.scale_[cols] + self.mean_[cols]
            z_csr.data = data
            return like_input(z_csr, source)
        z_arr = np.asarray(z, dtype=float)
        obs_mask = _ensure_mask(z_arr, mask)
        x: Float64Array = z_arr * self.scale_ + self.mean_
        x[~obs_mask] = np.nan
        return x


class MissingAwareMinMaxScaler(_BaseScaler):
    """Scale features to [0, 1] range while ignoring missing entries.

    Use every finite, nonzero observed range without an absolute near-zero
    cutoff. Zero or nonfinite ranges use a unit denominator. Wholly missing
    columns retain NaN extrema.


    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwareMinMaxScaler
        >>> values = np.array([[1.0], [2.0], [np.nan], [4.0]])
        >>> transformed = MissingAwareMinMaxScaler().fit_transform(values)
        >>> transformed.shape, bool(np.isnan(transformed[2, 0]))
        ((4, 1), True)
    """

    _accept_sparse = True

    data_min_: Float64Array | None
    data_max_: Float64Array | None
    data_range_: Float64Array | None

    def __init__(self) -> None:
        super().__init__()

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwareMinMaxScaler:
        """Learn preprocessing state from observed training entries.

        Args:
            x: Samples-by-features training table. NaNs are missing; sparse
                support follows this transformer's documented storage convention.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional dense observation mask; True denotes observed data.
                Sparse paths reject an extra mask.

        Returns:
            This fitted transformer. Inference reuses its training state.
        """
        with self._fitting():
            x = self._validate_input(x, mask, reset=True)
            if _is_sparse(x):
                x_csc = _to_csc(x)
                self.n_features_in_ = x_csc.shape[1]
                counts = _sparse_col_counts(x_csc)
                data_min = _sparse_safe_min(x_csc, counts)
                data_max = _sparse_safe_max(x_csc, counts)
            else:
                x_arr = np.asarray(x, dtype=float)
                obs_mask = _ensure_mask(x_arr, mask)
                self.n_features_in_ = x_arr.shape[1]
                data_min = np.full(self.n_features_in_, np.nan, dtype=float)
                data_max = np.full(self.n_features_in_, np.nan, dtype=float)
                for j in range(self.n_features_in_):
                    col_obs = obs_mask[:, j]
                    if not np.any(col_obs):
                        continue
                    col_vals = x_arr[col_obs, j]
                    data_min[j] = float(np.min(col_vals))
                    data_max[j] = float(np.max(col_vals))

            data_range = data_max - data_min
            data_range[~np.isfinite(data_range)] = 1.0
            zero_mask = np.equal(data_range, 0.0)
            data_range[zero_mask] = 1.0
            self.data_min_ = data_min
            self.data_max_ = data_max
            self.data_range_ = data_range
            return self

    def transform(
        self, x: object, mask: Mask | None = None
    ) -> Float64Array | CsrOutput:
        """Apply the fitted preprocessing state without estimating it again.

        Args:
            x: New rows with the fitted input feature count and order.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Transformed rows; missing observations remain missing in the
            transformer's dense or sparse output representation.
        """
        self._check_fitted()
        source = x
        x = self._validate_input(x, mask, reset=False)
        if self.data_min_ is None or self.data_range_ is None:
            raise RuntimeError("Scaler not fitted")
        if _is_sparse(x):
            x_csr = _to_csr(x, copy=True)
            if x_csr.shape[1] != len(self.data_min_):
                raise ValueError("Input feature count mismatch")
            data = x_csr.data
            cols = x_csr.indices
            data = (data - self.data_min_[cols]) / self.data_range_[cols]
            x_csr.data = data
            return like_input(x_csr, source)
        x_arr = np.asarray(x, dtype=float)
        obs_mask = _ensure_mask(x_arr, mask)
        z: Float64Array = (x_arr - self.data_min_) / self.data_range_
        z[~obs_mask] = np.nan
        return z

    def inverse_transform(
        self, z: object, mask: Mask | None = None
    ) -> Float64Array | CsrOutput:
        """Map transformed rows back using the fitted preprocessing state.

        Args:
            z: Rows with the fitted transformed feature count and order.
            mask: Optional observation mask matching the encoded representation.

        Returns:
            Decoded rows in the original feature layout. Lossy encodings need
            not reproduce the original input exactly.
        """
        self._check_fitted()
        source = z
        z = self._validate_inverse(z, mask, width=cast("int", self.n_features_in_))
        if self.data_min_ is None or self.data_range_ is None:
            raise RuntimeError("Scaler not fitted")
        if _is_sparse(z):
            z_csr = _to_csr(z, copy=True)
            data = z_csr.data
            cols = z_csr.indices
            data = data * self.data_range_[cols] + self.data_min_[cols]
            z_csr.data = data
            return like_input(z_csr, source)
        z_arr = np.asarray(z, dtype=float)
        obs_mask = _ensure_mask(z_arr, mask)
        x: Float64Array = z_arr * self.data_range_ + self.data_min_
        x[~obs_mask] = np.nan
        return x


class MissingAwareOrdinalEncoder(PreprocessorState):
    """Code ordered categorical columns as scaled numeric scores.

    Each column's levels map to equally spaced scores ``0, 1, ..., L - 1`` in
    their order, which are then scaled like a continuous column, so an
    ordinal variable enters the model as one numeric column rather than a
    one-hot block. ``inverse_transform`` maps scores back to the nearest
    level.

    Args:
        levels: The level order of every column. By default each column's
            sorted observed values.
        scaler: ``"standard"`` (zero mean and unit variance over observed
            scores) or ``"minmax"`` (scores in [0, 1]).
        handle_unknown: ``"raise"`` rejects values outside the fitted levels;
            ``"ignore"`` treats them as missing.

    After fitting, ``levels_`` holds each column's level order,
    ``feature_groups_`` maps each output column to its input column and
    ``feature_kinds_`` is ``"ordinal"`` for every column.


    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwareOrdinalEncoder
        >>> values = np.array([[0.0], [1.0], [np.nan], [0.0]])
        >>> transformed = MissingAwareOrdinalEncoder().fit_transform(values)
        >>> transformed.shape[0]
        4
    """

    _numeric_input = False

    levels_: list[list[object]]
    feature_names_out_: list[str]
    feature_groups_: IndexArray | None
    feature_kinds_: list[str]
    n_features_in_: int | None
    _scaler: _BaseScaler | None

    def __init__(
        self,
        *,
        levels: Sequence[Sequence[object]] | None = None,
        scaler: Literal["standard", "minmax"] = "standard",
        handle_unknown: Literal["ignore", "raise"] = "raise",
    ) -> None:
        self.levels = levels
        self.scaler = scaler
        self.handle_unknown = handle_unknown

    def _scores(self, x: InputArray, mask: BoolArray) -> tuple[Float64Array, BoolArray]:
        scores = np.full(x.shape, np.nan)
        known = mask.copy()
        for j, levels in enumerate(self.levels_):
            index = {level: k for k, level in enumerate(levels)}
            for i in np.nonzero(mask[:, j])[0]:
                k = index.get(x[i, j])
                if k is None:
                    if self.handle_unknown == "raise":
                        msg = f"Unknown level {x[i, j]!r} in ordinal column {j}"
                        raise ValueError(msg)
                    known[i, j] = False
                else:
                    scores[i, j] = float(k)
        return scores, known

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwareOrdinalEncoder:
        """Learn preprocessing state from observed training entries.

        Args:
            x: Samples-by-features training table. NaNs are missing; sparse
                support follows this transformer's documented storage convention.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional dense observation mask; True denotes observed data.
                Sparse paths reject an extra mask.

        Returns:
            This fitted transformer. Inference reuses its training state.
        """
        with self._fitting():
            x = cast("InputArray", self._validate_input(x, mask, reset=True))
            if self.scaler not in {"standard", "minmax"}:
                msg = f"scaler must be 'standard' or 'minmax', got {self.scaler!r}"
                raise ValueError(msg)
            x_arr = np.asarray(x)
            obs_mask = _ensure_mask(x_arr, mask)
            n_features = x_arr.shape[1]
            if self.levels is not None:
                if len(self.levels) != n_features:
                    msg = (
                        f"levels has {len(self.levels)} entries "
                        f"for {n_features} columns"
                    )
                    raise ValueError(msg)
                self.levels_ = [_declared_levels(levels) for levels in self.levels]
            else:
                self.levels_ = [
                    list[object](
                        sorted(
                            cast(
                                "Sequence[_Orderable]",
                                _safe_unique(x_arr[obs_mask[:, j], j]),
                            )
                        )
                    )
                    for j in range(n_features)
                ]
            scores, known = self._scores(x_arr, obs_mask)
            self._scaler = (
                MissingAwareStandardScaler()
                if self.scaler == "standard"
                else MissingAwareMinMaxScaler()
            )
            self._scaler.set_output(transform="default")
            self._scaler.fit(scores, mask=known)
            self.n_features_in_ = n_features
            self.feature_names_out_ = [f"col{j}" for j in range(n_features)]
            self.feature_groups_ = np.arange(n_features)
            self.feature_kinds_ = ["ordinal"] * n_features
            return self

    def transform(self, x: object, mask: Mask | None = None) -> Float64Array:
        """Apply the fitted preprocessing state without estimating it again.

        Args:
            x: New rows with the fitted input feature count and order.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Transformed rows; missing observations remain missing in the
            transformer's dense or sparse output representation.
        """
        self._check_fitted()
        x = cast("InputArray", self._validate_input(x, mask, reset=False))
        if self._scaler is None:
            raise RuntimeError("Encoder not fitted")
        x_arr = np.asarray(x)
        scores, known = self._scores(x_arr, _ensure_mask(x_arr, mask))
        return np.asarray(self._scaler.transform(scores, mask=known))

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> Float64Array:
        """Fit on the training table and return its transformed representation.

        Args:
            x: Samples-by-features training table.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Transformed training data, with missing observations preserved.
        """
        return self.fit(x, y, mask=mask).transform(x, mask)

    def inverse_transform(self, z: object, mask: Mask | None = None) -> ObjectArray:
        """Map transformed rows back using the fitted preprocessing state.

        Args:
            z: Rows with the fitted transformed feature count and order.
            mask: Optional observation mask matching the encoded representation.

        Returns:
            Decoded rows in the original feature layout. Lossy encodings need
            not reproduce the original input exactly.
        """
        self._check_fitted()
        z = cast(
            "InputArray",
            self._validate_inverse(z, mask, width=cast("int", self.n_features_in_)),
        )
        if self._scaler is None:
            raise RuntimeError("Encoder not fitted")
        z_arr = np.asarray(z, dtype=float)
        scores = np.asarray(self._scaler.inverse_transform(z_arr, mask=mask))
        out = np.full(z_arr.shape, np.nan, dtype=object)
        for j, levels in enumerate(self.levels_):
            column = scores[:, j]
            finite = np.isfinite(column)
            index = np.clip(np.rint(column[finite]), 0, len(levels) - 1).astype(int)
            out[finite, j] = [levels[k] for k in index]
        return out


DenseColumnEncoder = (
    MissingAwareOneHotEncoder
    | MissingAwareOrdinalEncoder
    | MissingAwareStandardScaler
    | MissingAwareMinMaxScaler
)


SparseColumnEncoder = (
    MissingAwareSparseOneHotEncoder
    | MissingAwareStandardScaler
    | MissingAwareMinMaxScaler
)
ColumnEncoder = DenseColumnEncoder | MissingAwareSparseOneHotEncoder


class _NumericAffine(TypedDict):
    offset: tuple[float, ...]
    weight: float


class _Orderable(Protocol):
    def __lt__(self, other: Self, /) -> bool: ...


@dataclass(frozen=True, slots=True)
class _ColumnPlan:
    """Immutable routing descriptor borrowing its fitted mutable encoder."""

    kind: Literal["categorical", "continuous", "ordinal"]
    encoder: ColumnEncoder
    slice_start: int
    slice_end: int


def _dense_column(x: InputArray, observed: Mask, j: int, kind: str) -> InputArray:
    """Return one column, without unobserved text that a scaler cannot read."""
    column = x[:, [j]]
    if kind == "continuous" and column.dtype.kind == "O":
        column[~observed[:, [j]]] = np.nan
    return column


class AutoEncoder(PreprocessorState):
    """Column-wise router that applies missing-aware OHE or scaling.

    After fitting, ``feature_groups_`` gives the input column of every
    output column and ``feature_kinds_`` the kind of every input column
    (``"categorical"``, ``"continuous"`` or ``"ordinal"``). Without
    ``column_types``, text columns are categorical, integer columns are
    categorical up to ``cardinality_threshold`` distinct values, and other numeric
    columns are continuous, also in tables that mix text and numbers. NumPy
    stores a table that holds only numbers, with a decimal column among them, as
    decimals; its integer columns are then continuous. Ordinal
    columns are never inferred: list them in ``column_types``, and they are coded as
    scaled numeric scores (see :class:`MissingAwareOrdinalEncoder`) with the
    ``continuous_scaler``. ``binary``, ``drop`` and
    ``block_weighting`` are passed to the dense one-hot encoder (see
    :class:`MissingAwareOneHotEncoder`).
    Dense fits expose ``encoding_schema_`` for encoding-aware categorical CV;
    sparse fits leave it ``None`` (component CV accepts dense input only).
    ``column_levels`` declares external nominal vocabularies or ordinal level
    orders; leave continuous columns and training-inferred vocabularies ``None``.

    Examples:
        >>> import numpy as np
        >>> from vbpca_py import AutoEncoder
        >>> raw = np.array(
        ...     [["west", 10.0], ["east", 20.0], ["north", 30.0], ["west", np.nan]],
        ...     dtype=object,
        ... )
        >>> encoder = AutoEncoder(column_types=["categorical", "continuous"])
        >>> encoded = encoder.fit_transform(raw)
        >>> encoded.shape, encoded.dtype.name
        ((4, 4), 'float64')
        >>> len(encoder.get_feature_names_out())
        4
        >>> schema = encoder.encoding_schema_
        >>> schema.validate(encoded.shape[1], strict_numeric=True)
        >>> [variable.kind for variable in schema.variables]
        ['categorical', 'continuous']
        >>> bool(np.isnan(encoded[3, 3]))
        True
        >>> decoded = encoder.inverse_transform(encoded)
        >>> decoded.shape
        (4, 2)
        >>> np.testing.assert_allclose(
        ...     decoded[:3, 1].astype(float), [10.0, 20.0, 30.0]
        ... )

        ``schema`` describes this fit. For raw-cell validation, fit a fresh
        encoder within every training fold; a schema alone does not prevent
        preprocessing leakage.
    """

    _numeric_input = False
    _accept_sparse = True

    n_features_in_: int | None
    feature_names_out_: list[str]
    feature_groups_: IndexArray | None
    feature_kinds_: list[str]
    encoding_schema_: EncodingSchema | None
    _plan: list[_ColumnPlan]

    def __init__(  # noqa: PLR0913
        self,
        *,
        cardinality_threshold: int = 20,
        continuous_scaler: Literal["standard", "minmax"] = "standard",
        handle_unknown: Literal["ignore", "raise"] = "ignore",
        mean_center_ohe: bool = False,
        column_types: Sequence[Literal["categorical", "continuous", "ordinal"]]
        | None = None,
        binary: Literal["single", "both"] = "single",
        drop: Literal["first"] | None = None,
        block_weighting: Literal["none", "equal_variance"] = "none",
        column_levels: Sequence[Sequence[object] | None] | None = None,
    ) -> None:
        self.cardinality_threshold = cardinality_threshold
        self.continuous_scaler = continuous_scaler
        self.handle_unknown = handle_unknown
        self.mean_center_ohe = mean_center_ohe
        self.column_types = column_types
        self.binary = binary
        self.drop = drop
        self.block_weighting = block_weighting
        self.column_levels = column_levels

    def _infer_kind(
        self, col: InputArray, mask: Mask, idx: int
    ) -> Literal["categorical", "continuous", "ordinal"]:
        if self.column_types is not None:
            return self.column_types[idx]
        observed = col[mask]
        if observed.size == 0 or (
            self.column_levels is not None and self.column_levels[idx] is not None
        ):
            return "categorical"
        if observed.dtype.kind == "O" and all(map(_is_number, observed)):
            # Mixed tables hold numbers as objects; judge them by their values.
            if not all(isinstance(value, Integral) for value in observed):
                return "continuous"
            distinct = len(set(observed))
        elif observed.dtype.kind in {"U", "S", "O"}:
            return "categorical"
        elif np.issubdtype(observed.dtype, np.integer):
            distinct = np.unique(observed).size
        else:
            return "continuous"
        return "categorical" if distinct <= self.cardinality_threshold else "continuous"

    def _infer_kind_sparse(
        self, col: SparseInput, idx: int
    ) -> Literal["categorical", "continuous", "ordinal"]:
        if self.column_types is not None:
            return self.column_types[idx]
        col_csr = _to_csr(col)
        data = np.asarray(col_csr.data)
        if data.size == 0:
            return "categorical"
        if np.issubdtype(data.dtype, np.integer):
            uniq = np.unique(data)
            return (
                "categorical"
                if uniq.size <= self.cardinality_threshold
                else "continuous"
            )
        return "continuous"

    def fit(  # noqa: PLR0914, PLR0915 - routing stages share one fit transaction
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> AutoEncoder:
        """Learn preprocessing state from observed training entries.

        Args:
            x: Samples-by-features training table. NaNs are missing; sparse
                support follows this transformer's documented storage convention.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional dense observation mask; True denotes observed data.
                Sparse paths reject an extra mask.

        Returns:
            This fitted transformer. Inference reuses its training state.
        """
        with self._fitting():
            x = self._validate_input(x, mask, reset=True)
            is_sparse = _is_sparse(x)
            self.encoding_schema_ = None
            if self.column_levels is not None and (
                is_sparse or len(self.column_levels) != x.shape[1]
            ):
                msg = "column_levels needs one entry per column of dense input"
                raise ValueError(msg)
            if is_sparse and mask is not None:
                raise ValueError("mask must be None when fitting sparse data")
            if is_sparse:
                x_csr = _to_csr(x)
                self.n_features_in_ = x_csr.shape[1]

                self._plan = []
                self.feature_names_out_ = []
                col_start = 0
                for j in range(self.n_features_in_):
                    kind = self._infer_kind_sparse(x_csr[:, [j]], j)
                    if kind == "ordinal":
                        msg = "ordinal columns are only supported for dense input"
                        raise ValueError(msg)
                    encoder: ColumnEncoder
                    if kind == "categorical":
                        encoder = MissingAwareSparseOneHotEncoder(
                            handle_unknown=self.handle_unknown,
                            mean_center=self.mean_center_ohe,
                        )
                    else:
                        encoder = (
                            MissingAwareStandardScaler()
                            if self.continuous_scaler == "standard"
                            else MissingAwareMinMaxScaler()
                        )
                    col_mat = _to_csr(x_csr[:, [j]])
                    encoder.set_output(transform="default")
                    encoder.fit(col_mat, mask=None)
                    z = encoder.transform(col_mat, mask=None)
                    width = z.shape[1]
                    if kind == "categorical" and hasattr(encoder, "categories_"):
                        names = [
                            f"col{j}_{c}" for c in getattr(encoder, "categories_", [])
                        ]
                    else:
                        names = [f"col{j}"] * width
                    self.feature_names_out_.extend(names)
                    self._plan.append(
                        _ColumnPlan(
                            kind=kind,
                            encoder=encoder,
                            slice_start=col_start,
                            slice_end=col_start + width,
                        )
                    )
                    col_start += width
                self._record_groups()
                return self

            x_dense = np.asarray(x)
            obs_mask = _ensure_mask(x_dense, mask)
            self.n_features_in_ = x_dense.shape[1]
            self._plan = []
            self.feature_names_out_ = []
            col_start = 0
            for j in range(self.n_features_in_):
                kind = (
                    self.column_types[j]
                    if self.column_types is not None
                    else self._infer_kind(x_dense[:, j], obs_mask[:, j], j)
                )
                encoder_dense = self._dense_encoder(
                    kind, None if self.column_levels is None else self.column_levels[j]
                )
                encoder_dense.set_output(transform="default")
                column = _dense_column(x_dense, obs_mask, j, kind)
                encoder_dense.fit(column, mask=obs_mask[:, [j]])
                z_dense = encoder_dense.transform(column, mask=obs_mask[:, [j]])
                width = z_dense.shape[1]
                self.feature_names_out_.extend(
                    getattr(encoder_dense, "feature_names_out_", [f"col{j}"] * width)
                )
                self._plan.append(
                    _ColumnPlan(
                        kind=kind,
                        encoder=encoder_dense,
                        slice_start=col_start,
                        slice_end=col_start + width,
                    )
                )
                col_start += width
            self._record_groups()
            self._record_schema()
            return self

    def _output_feature_names(self, input_features: ObjectArray) -> ObjectArray:
        return np.asarray(
            [
                name
                for original, plan in zip(input_features, self._plan, strict=True)
                for name in plan.encoder.get_feature_names_out([original])
            ],
            dtype=object,
        )

    def _record_schema(self) -> None:
        variables = []
        for plan in self._plan:
            if plan.kind == "categorical":
                schema = cast(
                    "MissingAwareOneHotEncoder", plan.encoder
                ).encoding_schema_
                if schema is None:
                    raise RuntimeError("categorical encoder has no fitted schema")
                variable = schema.variables[0]
                variables.append(
                    replace(
                        variable,
                        columns=tuple(c + plan.slice_start for c in variable.columns),
                    )
                )
            else:
                variables.append(
                    EncodedVariable(
                        kind=plan.kind,
                        columns=tuple(range(plan.slice_start, plan.slice_end)),
                        categories=tuple(
                            cast("MissingAwareOrdinalEncoder", plan.encoder).levels_[0]
                        )
                        if plan.kind == "ordinal"
                        else (),
                        **self._numeric_affine(plan),
                    )
                )
        self.encoding_schema_ = EncodingSchema(tuple(variables))

    def _dense_encoder(
        self,
        kind: Literal["categorical", "continuous", "ordinal"],
        levels: Sequence[object] | None = None,
    ) -> DenseColumnEncoder:
        if kind == "categorical":
            return MissingAwareOneHotEncoder(
                handle_unknown=self.handle_unknown,
                mean_center=self.mean_center_ohe,
                binary=self.binary,
                drop=self.drop,
                block_weighting=self.block_weighting,
                categories=[levels],
            )
        if kind == "ordinal":
            return MissingAwareOrdinalEncoder(
                scaler=self.continuous_scaler,
                handle_unknown=self.handle_unknown,
                levels=None if levels is None else [levels],
            )
        if levels is not None:
            msg = "continuous columns cannot have declared levels"
            raise ValueError(msg)
        if self.continuous_scaler == "standard":
            return MissingAwareStandardScaler()
        return MissingAwareMinMaxScaler()

    @staticmethod
    def _numeric_affine(plan: _ColumnPlan) -> _NumericAffine:
        scaler = (
            cast("MissingAwareOrdinalEncoder", plan.encoder)._scaler  # noqa: SLF001
            if plan.kind == "ordinal"
            else plan.encoder
        )
        if isinstance(scaler, MissingAwareStandardScaler):
            if scaler.mean_ is None or scaler.scale_ is None:
                raise RuntimeError("Numeric scaler not fitted")
            return {
                "offset": tuple(scaler.mean_),
                "weight": 1.0 / float(scaler.scale_[0]),
            }
        minmax = cast("MissingAwareMinMaxScaler", scaler)
        if minmax.data_min_ is None or minmax.data_range_ is None:
            raise RuntimeError("Numeric scaler not fitted")
        return {
            "offset": tuple(minmax.data_min_),
            "weight": 1.0 / float(minmax.data_range_[0]),
        }

    def _record_groups(self) -> None:
        widths = [plan.slice_end - plan.slice_start for plan in self._plan]
        self.feature_groups_ = np.repeat(np.arange(len(self._plan)), widths)
        self.feature_kinds_ = [plan.kind for plan in self._plan]

    def transform(self, x: object, mask: Mask | None = None) -> InputArray | CsrOutput:
        """Apply the fitted preprocessing state without estimating it again.

        Args:
            x: New rows with the fitted input feature count and order.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Transformed rows; missing observations remain missing in the
            transformer's dense or sparse output representation.
        """
        self._check_fitted()
        source = x
        x = self._validate_input(x, mask, reset=False)
        if self.n_features_in_ is None:
            raise RuntimeError("AutoEncoder not fitted")
        is_sparse = _is_sparse(x)
        if is_sparse:
            if mask is not None:
                raise ValueError("mask must be None when transforming sparse data")
            x_csr = _to_csr(x)
            parts_sparse: list[sp.csr_array] = []
            for col_idx, plan in enumerate(self._plan):
                z_part = cast(
                    "SparseColumnEncoder",
                    plan.encoder,
                ).transform(x_csr[:, [col_idx]], mask=None)
                parts_sparse.append(cast("sp.csr_array", z_part))
            if not parts_sparse:
                return like_input(sp.csr_array((x_csr.shape[0], 0)), source)
            return like_input(to_csr(sp.hstack(parts_sparse, format="csr")), source)

        x_dense = np.asarray(x)
        obs_mask = _ensure_mask(x_dense, mask)
        parts_dense: list[Float64Array] = []
        for col_idx, plan in enumerate(self._plan):
            z_dense = cast("DenseColumnEncoder", plan.encoder).transform(
                _dense_column(x_dense, obs_mask, col_idx, plan.kind),
                mask=obs_mask[:, [col_idx]],
            )
            parts_dense.append(cast("Float64Array", z_dense))
        if not parts_dense:
            return np.empty((x_dense.shape[0], 0))
        return np.concatenate(tuple(parts_dense), axis=1)

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> InputArray | CsrOutput:
        """Fit on the training table and return its transformed representation.

        Args:
            x: Samples-by-features training table.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional observation mask, as in ``fit``.

        Returns:
            Transformed training data, with missing observations preserved.
        """
        return self.fit(x, y, mask=mask).transform(x, mask)

    def inverse_transform(
        self, z: object, mask: Mask | None = None
    ) -> InputArray | CsrOutput:
        """Map transformed rows back using the fitted preprocessing state.

        Args:
            z: Rows with the fitted transformed feature count and order.
            mask: Optional observation mask matching the encoded representation.

        Returns:
            Decoded rows in the original feature layout. Lossy encodings need
            not reproduce the original input exactly.
        """
        self._check_fitted()
        source = z
        z = self._validate_inverse(
            z,
            mask,
            width=sum(plan.slice_end - plan.slice_start for plan in self._plan),
            mask_widths=[plan.slice_end - plan.slice_start for plan in self._plan],
        )
        if self.n_features_in_ is None:
            raise RuntimeError("AutoEncoder not fitted")
        if _is_sparse(z):
            if mask is not None:
                msg = "mask must be None when inverse_transform on sparse data"
                raise ValueError(msg)
            z_csr = _to_csr(z)
            col_blocks: list[sp.csr_array] = []
            for plan in self._plan:
                col_idx = np.arange(plan.slice_start, plan.slice_end, dtype=int)
                block_csr = z_csr[:, col_idx]
                inv = cast(
                    "SparseColumnEncoder",
                    plan.encoder,
                ).inverse_transform(block_csr, mask=None)
                if not sp.issparse(inv):
                    msg = (
                        "sparse inverse_transform requires encoder to return a"
                        f" sparse matrix (column kind={plan.kind})"
                    )
                    raise ValueError(msg)
                inv_csr = sp.csr_array(inv)
                if inv_csr.shape[1] != 1:
                    msg = (
                        "encoder inverse must output a single column for sparse decode"
                    )
                    raise ValueError(msg)
                col_blocks.append(inv_csr)
            if not col_blocks:
                return like_input(sp.csr_array((z_csr.shape[0], 0)), source)
            return like_input(to_csr(sp.hstack(col_blocks, format="csr")), source)

        z_arr = np.asarray(z)
        out_cols: list[InputArray] = []
        for j, plan in enumerate(self._plan):
            block = z_arr[:, plan.slice_start : plan.slice_end]
            inverse_mask = (
                None if mask is None else np.asarray(mask, dtype=bool)[:, [j]]
            )
            inv_dense = cast("DenseColumnEncoder", plan.encoder).inverse_transform(
                block, mask=inverse_mask
            )
            out_cols.append(cast("InputArray", inv_dense)[:, 0])
        return np.column_stack(out_cols)


# ── Distributional transforms (#80) ──────────────────────────────────────


class MissingAwareLogTransformer(PreprocessorState):
    """Apply ``log1p`` (or ``log(x + offset)``) while preserving NaN entries.

    This is a *pre-scaling* transform: compress right-skewed features
    before standardisation so that the standard deviation better reflects
    the bulk of the data rather than extreme tails.

    Args:
        offset: Additive constant before taking the log.  The default
            ``1.0`` gives the standard ``log1p`` transform.


    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwareLogTransformer
        >>> values = np.array([[1.0], [2.0], [np.nan], [4.0]])
        >>> transformed = MissingAwareLogTransformer().fit_transform(values)
        >>> transformed.shape, bool(np.isnan(transformed[2, 0]))
        ((4, 1), True)
    """

    n_features_in_: int | None

    def __init__(self, *, offset: float = 1.0) -> None:
        self.offset = offset

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwareLogTransformer:
        """Record input width (stateless transform)."""
        with self._fitting():
            x = cast("InputArray", self._validate_input(x, mask, reset=True))
            if self.offset <= 0:
                msg = "offset must be positive"
                raise ValueError(msg)
            self.n_features_in_ = np.asarray(x).shape[1]
            return self

    def transform(self, x: object, mask: Mask | None = None) -> Float64Array:
        """Apply ``log(x + offset)`` to observed entries."""
        self._check_fitted()
        x = cast("InputArray", self._validate_input(x, mask, reset=False))
        if self.n_features_in_ is None:
            raise RuntimeError("Transformer not fitted")
        x_arr = np.asarray(x, dtype=float)
        obs = _ensure_mask(x_arr, mask)
        out = np.full_like(x_arr, np.nan)
        out[obs] = np.log(x_arr[obs] + self.offset)
        return out

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> Float64Array:
        """Fit on observed training values, then transform the training rows.

        Args:
            x: Samples-by-features numeric table, with NaNs for missing entries.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional Boolean observation mask; True marks observed values.

        Returns:
            Transformed training rows, retaining NaN missing entries.
        """
        return self.fit(x, y, mask=mask).transform(x, mask)

    def inverse_transform(self, z: object, mask: Mask | None = None) -> Float64Array:
        """Reverse via ``exp(z) - offset``."""
        self._check_fitted()
        z = cast(
            "InputArray",
            self._validate_inverse(z, mask, width=cast("int", self.n_features_in_)),
        )
        if self.n_features_in_ is None:
            raise RuntimeError("Transformer not fitted")
        z_arr = np.asarray(z, dtype=float)
        obs = _ensure_mask(z_arr, mask)
        out = np.full_like(z_arr, np.nan)
        out[obs] = np.exp(z_arr[obs]) - self.offset
        return out


def _log_ratio_basis(basis: object | None, n_parts: int) -> Float64Array:
    """Return the orthonormal contrasts of the isometric log-ratios.

    Returns:
        Checked array of shape ``(n_parts, n_parts - 1)``.

    Raises:
        ValueError: The given columns are not orthonormal contrasts.
    """
    if basis is None:
        # Contrast k is the mean of the first k logarithms minus the next one.
        k = np.arange(1, n_parts, dtype=float)
        default: Float64Array = np.triu(np.ones((n_parts, n_parts - 1))) / k
        default[np.arange(1, n_parts), np.arange(n_parts - 1)] = -1.0
        scaled: Float64Array = default * np.sqrt(k / (k + 1))
        return scaled
    given = np.array(basis, dtype=float)
    if given.shape != (n_parts, n_parts - 1):
        msg = f"basis must have shape {(n_parts, n_parts - 1)}, got {given.shape}"
        raise ValueError(msg)
    if not (
        np.allclose(given.T @ given, np.eye(n_parts - 1), rtol=0.0, atol=1e-8)
        and np.allclose(given.sum(axis=0), 0.0, rtol=0.0, atol=1e-8)
    ):
        msg = "basis must have orthonormal columns that each sum to zero"
        raise ValueError(msg)
    # Rounding errors must not make a contrast depend on a missing part.
    given[np.abs(given) < 1e-12] = 0.0
    return given


class MissingAwareLogRatioTransformer(PreprocessorState):
    """Express parts of a whole as log-ratios, with explicit rules for gaps.

    Each row holds the positive parts of one composition, such as proportions,
    concentrations or relative abundances. Only ratios between parts matter, so a
    factor that is common to a row has no effect.

    With all parts observed, ``"clr"`` gives the logarithm of each part minus the
    mean logarithm of the row. These values keep the names of the parts and sum to
    zero. ``"ilr"`` gives one coordinate less, in an orthonormal basis, so the
    values are not tied by a sum. Distances between rows are the Aitchison
    distances for both.

    Args:
        method: ``"clr"`` for centred or ``"ilr"`` for isometric log-ratios.
        missing: What a missing part means. ``"error"`` refuses it.
            ``"propagate"`` returns each value that depends on a missing part as
            missing: with ``"clr"`` this is the complete row, with ``"ilr"`` the
            coordinates whose contrast uses the part. ``"observed"``, for
            ``"clr"`` only, takes the mean logarithm of the observed parts. Values
            of rows with different missing parts then have different references:
            such a row is shifted by an unknown constant compared with its complete
            composition. A row with fewer than two observed parts has no log-ratio
            and becomes missing.
        zero_replacement: Positive value, in the units of the data, that replaces
            zeros before the logarithm. By default zeros are refused, because their
            log-ratios are infinite. The value is a modelling choice and can
            dominate the result, so compare several.
        basis: Contrasts for ``"ilr"``, with shape ``(parts, parts - 1)`` and
            orthonormal columns that each sum to zero. In the default, coordinate
            ``k = 1, 2, ...`` is ``sqrt(k / (k + 1))`` times the mean logarithm of
            the first ``k`` parts minus the logarithm of part ``k + 1``, and its
            output name is ``ilr0`` for ``k = 1``. Put parts that are often missing
            last, because fewer coordinates use them.

    Note:
        ``inverse_transform`` returns parts that sum to one, since the total of a
        row is not part of its log-ratios. Rows with a missing value are missing,
        except with ``missing="observed"``, where the observed parts sum to one if
        there are at least two.

    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwareLogRatioTransformer
        >>> parts = np.array([[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]])
        >>> ratios = MissingAwareLogRatioTransformer(method="ilr")
        >>> values = ratios.fit_transform(parts)
        >>> values.shape, bool(np.allclose(ratios.inverse_transform(values), parts))
        ((2, 2), True)
        >>> parts[0, 2] = np.nan
        >>> ratios.set_params(missing="propagate").fit_transform(parts).round(3)
        array([[-0.287,    nan],
               [ 0.   ,  0.566]])
    """

    n_features_in_: int | None
    basis_: Float64Array

    def __init__(
        self,
        *,
        method: Literal["clr", "ilr"] = "clr",
        missing: Literal["error", "propagate", "observed"] = "error",
        zero_replacement: float | None = None,
        basis: object | None = None,
    ) -> None:
        self.method = method
        self.missing = missing
        self.zero_replacement = zero_replacement
        self.basis = basis

    def __sklearn_tags__(self) -> Tags:  # noqa: PLW3201 - sklearn protocol
        """Declare positive input, and missing values only where they are allowed."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = self.missing != "error"
        tags.input_tags.positive_only = True
        return tags

    def _check_parameters(self) -> None:
        if self.method not in {"clr", "ilr"}:
            msg = f"method must be 'clr' or 'ilr', got {self.method!r}"
            raise ValueError(msg)
        if self.missing not in {"error", "propagate", "observed"}:
            msg = (
                "missing must be 'error', 'propagate' or 'observed', "
                f"got {self.missing!r}"
            )
            raise ValueError(msg)
        if self.method == "ilr" and self.missing == "observed":
            msg = "missing='observed' requires method='clr'; use 'propagate' for 'ilr'"
            raise ValueError(msg)
        if self.method == "clr" and self.basis is not None:
            msg = "basis requires method='ilr'"
            raise ValueError(msg)
        value = self.zero_replacement
        if value is not None and not (_is_number(value) and 0 < value < np.inf):
            msg = f"zero_replacement must be a positive number, got {value!r}"
            raise ValueError(msg)

    def _check_current(self) -> None:
        """Refuse parameters that were changed to invalid ones after the fit."""
        self._check_fitted()
        self._check_parameters()
        if (self.method == "ilr") != hasattr(self, "basis_"):
            msg = "method was changed after fit; call fit again"
            raise ValueError(msg)

    def _logarithms(
        self, x: InputArray, mask: Mask | None
    ) -> tuple[Float64Array, BoolArray]:
        """Check the parts and return their logarithms, with zeros at gaps."""
        parts = np.asarray(x, dtype=float)
        observed = _ensure_mask(parts, mask)
        if self.missing == "error" and not observed.all():
            row, column = np.argwhere(~observed)[0]
            msg = (
                f"Row {row} misses part {column} (NaN or masked). Choose "
                "missing='propagate' or, for 'clr', missing='observed'"
            )
            raise ValueError(msg)
        values = np.where(observed, parts, 1.0)
        if np.any(values < 0):
            row, column = np.argwhere(values < 0)[0]
            msg = (
                "Negative values in data: parts of a composition must be positive, "
                f"got {values[row, column]} in row {row}, part {column}"
            )
            raise ValueError(msg)
        zero = values == 0
        if zero.any():
            if self.zero_replacement is None:
                row, column = np.argwhere(zero)[0]
                msg = (
                    f"Part {column} of row {row} is zero, and its log-ratios are "
                    "infinite. Set zero_replacement to a positive value"
                )
                raise ValueError(msg)
            values[zero] = self.zero_replacement
        logs: Float64Array = np.log(values)
        return logs, observed

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwareLogRatioTransformer:
        """Check the parts and record the basis; no values are learned."""
        with self._fitting():
            x = cast("InputArray", self._validate_input(x, mask, reset=True))
            self._check_parameters()
            n_parts = x.shape[1]
            if n_parts < 2:
                msg = (
                    f"Found array with {n_parts} feature(s): log-ratios need two parts"
                )
                raise ValueError(msg)
            self._logarithms(x, mask)
            if self.method == "ilr":
                self.basis_ = _log_ratio_basis(self.basis, n_parts)
            self.n_features_in_ = n_parts
            return self

    def _output_feature_names(self, input_features: ObjectArray) -> ObjectArray:
        if self.method == "clr":
            return input_features
        names = [f"ilr{k}" for k in range(len(input_features) - 1)]
        return np.asarray(names, dtype=object)

    def transform(self, x: object, mask: Mask | None = None) -> Float64Array:
        """Return the log-ratios of each row.

        Args:
            x: Rows of parts, with NaNs for missing ones.
            mask: Optional Boolean observation mask; True marks observed values.

        Returns:
            Log-ratios of shape ``(rows, parts)`` for ``"clr"`` and
            ``(rows, parts - 1)`` for ``"ilr"``.
        """
        self._check_current()
        x = cast("InputArray", self._validate_input(x, mask, reset=False))
        logs, observed = self._logarithms(x, mask)
        if self.method == "ilr":
            uses_gap = ((~observed).astype(float) @ (self.basis_ != 0)) > 0
            coordinates: Float64Array = np.where(uses_gap, np.nan, logs @ self.basis_)
            return coordinates
        count = observed.sum(axis=1, keepdims=True)
        mean = (logs * observed).sum(axis=1, keepdims=True) / np.maximum(count, 1)
        usable = observed & (count >= 2)
        if self.missing != "observed":
            usable &= observed.all(axis=1, keepdims=True)
        centred: Float64Array = np.where(usable, logs - mean, np.nan)
        return centred

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> Float64Array:
        """Fit on the training rows, then transform them.

        Args:
            x: Rows of parts, with NaNs for missing ones.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional Boolean observation mask; True marks observed values.

        Returns:
            Log-ratios of the training rows.
        """
        return self.fit(x, y, mask=mask).transform(x, mask)

    def inverse_transform(self, z: object, mask: Mask | None = None) -> Float64Array:
        """Return the parts that have the given log-ratios and sum to one.

        Args:
            z: Log-ratios. Those of ``"clr"`` need not sum to zero, as in a
                reconstruction by a model.
            mask: Optional Boolean observation mask; True marks observed values.

        Returns:
            Positive parts of shape ``(rows, parts)``.
        """
        self._check_current()
        n_parts = cast("int", self.n_features_in_)
        width = n_parts - 1 if self.method == "ilr" else n_parts
        z = cast("InputArray", self._validate_inverse(z, mask, width=width))
        ratios = np.asarray(z, dtype=float)
        observed = _ensure_mask(ratios, mask)
        if self.missing == "observed":
            observed &= observed.sum(axis=1, keepdims=True) >= 2
        else:
            observed = np.broadcast_to(
                observed.all(axis=1, keepdims=True), (len(ratios), n_parts)
            )
        if self.method == "ilr":
            ratios = np.matmul(ratios, self.basis_.T)
        logs = np.where(observed, ratios, -np.inf)
        peak = logs.max(axis=1, keepdims=True)
        scaled = np.exp(logs - np.where(np.isfinite(peak), peak, 0.0))
        total = scaled.sum(axis=1, keepdims=True)
        parts: Float64Array = np.where(
            observed, scaled / np.where(total > 0, total, 1.0), np.nan
        )
        return parts


class MissingAwareWinsorizer(PreprocessorState):
    """Clip features at fitted percentiles while preserving NaN entries.

    Winsorization prevents outlier-driven variance inflation *before*
    scaling, so that z-scoring better equalises feature scales.

    Args:
        lower_quantile: Lower clipping quantile (default ``0.01``).
        upper_quantile: Upper clipping quantile (default ``0.99``).

    Note:
        This transform is lossy — ``inverse_transform`` is a no-op
        (returns data unchanged) because the original tail values
        cannot be recovered.


    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwareWinsorizer
        >>> values = np.array([[1.0], [2.0], [np.nan], [4.0]])
        >>> transformed = MissingAwareWinsorizer().fit_transform(values)
        >>> transformed.shape, bool(np.isnan(transformed[2, 0]))
        ((4, 1), True)
    """

    n_features_in_: int | None
    lower_: Float64Array | None
    upper_: Float64Array | None

    def __init__(
        self,
        *,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
    ) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwareWinsorizer:
        """Compute per-column clipping bounds from observed values."""
        with self._fitting():
            x = cast("InputArray", self._validate_input(x, mask, reset=True))
            if not 0.0 <= self.lower_quantile < self.upper_quantile <= 1.0:
                msg = "quantiles must satisfy 0 <= lower < upper <= 1"
                raise ValueError(msg)
            x_arr = np.asarray(x, dtype=float)
            obs = _ensure_mask(x_arr, mask)
            n_features = x_arr.shape[1]
            self.n_features_in_ = n_features
            lo = np.full(n_features, np.nan)
            hi = np.full(n_features, np.nan)
            for j in range(n_features):
                col_obs = x_arr[obs[:, j], j]
                if col_obs.size == 0:
                    continue
                lo[j] = float(np.quantile(col_obs, self.lower_quantile))
                hi[j] = float(np.quantile(col_obs, self.upper_quantile))
            self.lower_ = lo
            self.upper_ = hi
            return self

    def transform(self, x: object, mask: Mask | None = None) -> Float64Array:
        """Clip observed entries to fitted bounds."""
        self._check_fitted()
        x = cast("InputArray", self._validate_input(x, mask, reset=False))
        if self.lower_ is None or self.upper_ is None:
            raise RuntimeError("Transformer not fitted")
        x_arr = np.asarray(x, dtype=float)
        obs = _ensure_mask(x_arr, mask)
        out = np.full_like(x_arr, np.nan)
        for j in range(x_arr.shape[1]):
            col_obs = obs[:, j]
            out[col_obs, j] = np.clip(x_arr[col_obs, j], self.lower_[j], self.upper_[j])
        return out

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> Float64Array:
        """Fit on observed training values, then transform the training rows.

        Args:
            x: Samples-by-features numeric table, with NaNs for missing entries.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional Boolean observation mask; True marks observed values.

        Returns:
            Transformed training rows, retaining NaN missing entries.
        """
        return self.fit(x, y, mask=mask).transform(x, mask)

    def inverse_transform(
        self,
        z: object,
        mask: Mask | None = None,
    ) -> Float64Array:
        """No-op: winsorization is lossy.

        Returns a copy of the input unchanged.
        """
        self._check_fitted()
        z = cast(
            "InputArray",
            self._validate_inverse(z, mask, width=cast("int", self.n_features_in_)),
        )
        return np.asarray(z, dtype=float).copy()


class MissingAwarePowerTransformer(PreprocessorState):
    """Yeo-Johnson variance-stabilising transform preserving NaN entries.

    Supports mixed-sign data.  The transform is applied element-wise
    with a per-column ``lmbda`` parameter estimated by maximum
    likelihood on observed values.

    Args:
        standardize: If ``True`` (default), z-score the transformed
            output so each feature has zero mean and unit variance.


    Examples:
        >>> import numpy as np
        >>> from vbpca_py import MissingAwarePowerTransformer
        >>> values = np.array([[1.0], [2.0], [np.nan], [4.0]])
        >>> transformed = MissingAwarePowerTransformer().fit_transform(values)
        >>> transformed.shape, bool(np.isnan(transformed[2, 0]))
        ((4, 1), True)
    """

    n_features_in_: int | None
    lambdas_: Float64Array | None
    mean_: Float64Array | None
    scale_: Float64Array | None

    def __init__(self, *, standardize: bool = True) -> None:
        self.standardize = standardize

    # ── Yeo-Johnson element-wise helpers ──

    @staticmethod
    def _yj_transform(x: Float64Array, lmbda: float) -> Float64Array:
        """Vectorised Yeo-Johnson forward transform for a single lambda."""
        out = np.zeros_like(x, dtype=float)
        pos = x >= 0
        neg = ~pos

        if np.abs(lmbda) > 1e-10:
            out[pos] = ((x[pos] + 1.0) ** lmbda - 1.0) / lmbda
        else:
            out[pos] = np.log1p(x[pos])

        if np.abs(lmbda - 2.0) > 1e-10:
            out[neg] = -((-x[neg] + 1.0) ** (2.0 - lmbda) - 1.0) / (2.0 - lmbda)
        else:
            out[neg] = -np.log1p(-x[neg])

        return out

    @staticmethod
    def _yj_inverse(z: Float64Array, lmbda: float) -> Float64Array:
        """Vectorised Yeo-Johnson inverse transform for a single lambda."""
        out = np.zeros_like(z, dtype=float)
        pos = z >= 0
        neg = ~pos

        if np.abs(lmbda) > 1e-10:
            out[pos] = (z[pos] * lmbda + 1.0) ** (1.0 / lmbda) - 1.0
        else:
            out[pos] = np.expm1(z[pos])

        if np.abs(lmbda - 2.0) > 1e-10:
            out[neg] = 1.0 - (-(2.0 - lmbda) * z[neg] + 1.0) ** (1.0 / (2.0 - lmbda))
        else:
            out[neg] = -np.expm1(-z[neg])

        return out

    @staticmethod
    def _yj_neg_loglik(lmbda: float, x_obs: Float64Array) -> float:
        """Negative profile log-likelihood for Yeo-Johnson lambda."""
        n = x_obs.size
        if n == 0:
            return 0.0
        y = MissingAwarePowerTransformer._yj_transform(x_obs, lmbda)
        var = float(np.var(y))
        if var <= 0:
            return 1e18
        loglik = -0.5 * n * np.log(var)
        loglik += (lmbda - 1.0) * np.sum(np.sign(x_obs) * np.log1p(np.abs(x_obs)))
        return float(-loglik)

    def fit(
        self,
        x: object,
        y: object = None,  # noqa: ARG002 - unsupervised transformer protocol
        *,
        mask: Mask | None = None,
    ) -> MissingAwarePowerTransformer:
        """Estimate per-column Yeo-Johnson lambda by profile MLE."""
        with self._fitting():
            x = cast("InputArray", self._validate_input(x, mask, reset=True))
            from scipy.optimize import minimize_scalar  # noqa: PLC0415

            x_arr = np.asarray(x, dtype=float)
            obs = _ensure_mask(x_arr, mask)
            n_features = x_arr.shape[1]
            self.n_features_in_ = n_features
            lambdas = np.ones(n_features)

            for j in range(n_features):
                col_obs = x_arr[obs[:, j], j]
                if col_obs.size < 2:
                    continue
                res = minimize_scalar(
                    self._yj_neg_loglik,
                    bounds=(-2.0, 5.0),
                    args=(col_obs,),
                    method="bounded",
                )
                lambdas[j] = float(res.x)

            self.lambdas_ = lambdas

            # Compute standardisation stats on the transformed data.
            transformed = self._apply_yj(x_arr, obs)
            means = np.nanmean(transformed, axis=0)
            scales = np.nanstd(transformed, axis=0)
            scales[~np.isfinite(scales) | np.isclose(scales, 0.0)] = 1.0
            self.mean_ = means
            self.scale_ = scales
            return self

    def _apply_yj(self, x: Float64Array, obs: BoolArray) -> Float64Array:
        """Apply per-column Yeo-Johnson, preserving NaN."""
        if self.lambdas_ is None:
            raise RuntimeError("Transformer not fitted")
        out = np.full_like(x, np.nan)
        for j in range(x.shape[1]):
            col_obs = obs[:, j]
            out[col_obs, j] = self._yj_transform(x[col_obs, j], self.lambdas_[j])
        return out

    def transform(self, x: object, mask: Mask | None = None) -> Float64Array:
        """Apply Yeo-Johnson transform and optional standardisation."""
        self._check_fitted()
        x = cast("InputArray", self._validate_input(x, mask, reset=False))
        if self.lambdas_ is None:
            raise RuntimeError("Transformer not fitted")
        x_arr = np.asarray(x, dtype=float)
        obs = _ensure_mask(x_arr, mask)
        out = self._apply_yj(x_arr, obs)
        if self.standardize and self.mean_ is not None and self.scale_ is not None:
            out = (out - self.mean_) / self.scale_
            out[~obs] = np.nan
        return out

    def fit_transform(
        self, x: object, y: object = None, *, mask: Mask | None = None
    ) -> Float64Array:
        """Fit on observed training values, then transform the training rows.

        Args:
            x: Samples-by-features numeric table, with NaNs for missing entries.
            y: Ignored target, accepted for sklearn compatibility.
            mask: Optional Boolean observation mask; True marks observed values.

        Returns:
            Transformed training rows, retaining NaN missing entries.
        """
        return self.fit(x, y, mask=mask).transform(x, mask)

    def inverse_transform(self, z: object, mask: Mask | None = None) -> Float64Array:
        """Reverse transform: un-standardise then invert Yeo-Johnson."""
        self._check_fitted()
        z = cast(
            "InputArray",
            self._validate_inverse(z, mask, width=cast("int", self.n_features_in_)),
        )
        if self.lambdas_ is None:
            raise RuntimeError("Transformer not fitted")
        z_arr = np.asarray(z, dtype=float)
        obs = _ensure_mask(z_arr, mask)
        out = z_arr.copy()
        if self.standardize and self.mean_ is not None and self.scale_ is not None:
            out = out * self.scale_ + self.mean_
        result = np.full_like(out, np.nan)
        for j in range(out.shape[1]):
            col_obs = obs[:, j]
            result[col_obs, j] = self._yj_inverse(out[col_obs, j], self.lambdas_[j])
        return result


# ── Data diagnostics (#81) ───────────────────────────────────────────────


@dataclass(slots=True)
class DataReport:
    """Mutable report assembled by :func:`check_data` preflight validation.

    Attributes:
        warnings: Human-readable diagnostic messages.
        summary: Per-feature statistics dictionary.
        suggested_pretransforms: Mapping of column index (or name) to a
            suggested transform string (e.g. ``"log1p"``).
        passed: ``True`` when no warnings were raised.
        suggested_feature_groups: Variable label per column when one-hot
            blocks were detected (pass as ``CVConfig(feature_groups=...)``),
            otherwise ``None``.
        missingness: Overall and per-row missing fractions, complete rows,
            the number of distinct missingness patterns, rows above the
            missing-fraction threshold and, with ``mcar_test=True``, the
            pairs tested and flagged by the MCAR screen.


    Examples:
        >>> from vbpca_py import DataReport
        >>> report = DataReport()
        >>> report.passed, report.warnings
        (True, [])
    """

    warnings: list[str] = field(default_factory=list)
    summary: dict[str, dict[str, float]] = field(default_factory=dict)
    suggested_pretransforms: dict[str | int, str] = field(default_factory=dict)
    passed: bool = True
    suggested_feature_groups: list[int] | None = None
    missingness: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _CheckDataConfig:
    """Internal container for :func:`check_data` thresholds."""

    skewness_threshold: float
    outlier_mad_threshold: float
    near_zero_var_eps: float
    missing_fraction_warn: float
    n_samples: int
    emit_warnings: bool


def _emit(report: DataReport, msg: str, *, emit: bool) -> None:
    """Append *msg* to *report* and optionally emit a stdlib warning."""
    report.warnings.append(msg)
    if emit:
        _warnings_mod.warn(msg, UserWarning, stacklevel=3)


def _check_missing(
    obs: Float64Array,
    name: str,
    col_summary: dict[str, float],
    cfg: _CheckDataConfig,
    report: DataReport,
) -> None:
    frac = 1.0 - obs.size / max(cfg.n_samples, 1)
    col_summary["missing_fraction"] = frac
    if frac >= cfg.missing_fraction_warn:
        _emit(
            report,
            f"{name}: {frac:.0%} missing"
            " — high missingness degrades covariance estimates",
            emit=cfg.emit_warnings,
        )


def _check_variance(
    obs: Float64Array,
    name: str,
    col_summary: dict[str, float],
    cfg: _CheckDataConfig,
    report: DataReport,
) -> bool:
    """Return ``True`` if the column has meaningful variance."""
    variance = float(np.var(obs))
    col_summary["variance"] = variance
    if variance < cfg.near_zero_var_eps:
        _emit(
            report,
            f"{name}: near-zero variance ({variance:.2e})"
            " — feature carries no information",
            emit=cfg.emit_warnings,
        )
        return False
    return True


def _check_skewness(
    obs: Float64Array,
    name: str,
    col_summary: dict[str, float],
    cfg: _CheckDataConfig,
    report: DataReport,
) -> None:
    std = float(np.std(obs))
    skew = float(np.mean(((obs - np.mean(obs)) / std) ** 3)) if std > 0 else 0.0
    col_summary["skewness"] = skew
    if abs(skew) > cfg.skewness_threshold:
        _emit(
            report,
            f"{name}: skewness={skew:.1f}"
            " — consider log or power transform before scaling",
            emit=cfg.emit_warnings,
        )
        if skew > 0 and float(np.min(obs)) >= 0:
            report.suggested_pretransforms[name] = "log1p"
        else:
            report.suggested_pretransforms[name] = "power"


def _check_outliers(
    obs: Float64Array,
    name: str,
    col_summary: dict[str, float],
    cfg: _CheckDataConfig,
    report: DataReport,
) -> None:
    median = float(np.median(obs))
    mad = float(np.median(np.abs(obs - median)))
    if mad <= 0:
        return
    z_scores = np.abs(obs - median) / mad
    outlier_frac = float(np.mean(z_scores > cfg.outlier_mad_threshold))
    col_summary["outlier_fraction"] = outlier_frac
    if outlier_frac > 0.01:
        _emit(
            report,
            f"{name}: {outlier_frac:.1%} of entries are outliers"
            f" (>{cfg.outlier_mad_threshold} MAD)"
            " — consider winsorization before scaling",
            emit=cfg.emit_warnings,
        )
        if name not in report.suggested_pretransforms:
            report.suggested_pretransforms[name] = "winsorize"


def check_data(  # noqa: PLR0913
    x: InputArray,
    *,
    mask: Mask | None = None,
    column_names: Sequence[str] | None = None,
    skewness_threshold: float = 2.0,
    outlier_mad_threshold: float = 5.0,
    near_zero_var_eps: float = 1e-10,
    missing_fraction_warn: float = 0.5,
    warn: bool = False,
    mcar_test: bool = False,
) -> DataReport:
    """Run preflight diagnostics on a data matrix before VBPCA fitting.

    Checks focus on *scale comparability* — conditions that cause
    individual features to dominate the decomposition — rather than
    distributional shape. Categorical encodings are also checked: one-hot
    blocks are detected (see ``suggested_feature_groups``), and rare levels,
    single-indicator binary variables and ordinal-looking integer codes are
    flagged.

    Args:
        x: Data matrix of shape ``(n_samples, n_features)``.
        mask: Optional boolean observation mask with the same shape as ``x``.
            Entries are included only when the mask is true and the data value
            is finite.
        column_names: Optional feature names for readable messages.
        skewness_threshold: Absolute skewness above which a feature is
            flagged (default ``2.0``).
        outlier_mad_threshold: Number of MADs from the median beyond
            which an entry is considered an outlier (default ``5.0``).
        near_zero_var_eps: Variance threshold below which a feature is
            flagged as near-zero-variance (default ``1e-10``).
        missing_fraction_warn: Per-feature and per-row missing fraction
            above which a warning is emitted (default ``0.5``).
        warn: If ``True``, also emit :func:`warnings.warn` for each
            issue.
        mcar_test: If ``True``, screen for missingness that depends on
            observed values: each continuous column is compared between rows
            where another column is missing and rows where it is observed
            (Welch's t-test, Bonferroni-corrected). A flagged pair is
            evidence against MCAR; no flag does not establish MCAR.

    Returns:
        A :class:`DataReport` with warnings, per-feature summary, and
        suggested pre-transforms.


    Examples:
        >>> import numpy as np
        >>> from vbpca_py import check_data
        >>> report = check_data(np.array([[1.0, 2.0], [2.0, 4.0], [4.0, 3.0]]))
        >>> isinstance(report.warnings, list)
        True
    """
    x_arr: Float64Array = np.asarray(x, dtype=float)
    n_samples, n_features = x_arr.shape
    observed = _ensure_mask(x_arr, mask)
    report = DataReport()
    cfg = _CheckDataConfig(
        skewness_threshold=skewness_threshold,
        outlier_mad_threshold=outlier_mad_threshold,
        near_zero_var_eps=near_zero_var_eps,
        missing_fraction_warn=missing_fraction_warn,
        n_samples=n_samples,
        emit_warnings=warn,
    )

    for j in range(n_features):
        col = x_arr[:, j]
        name = column_names[j] if column_names is not None else str(j)
        obs = col[observed[:, j]]
        col_summary: dict[str, float] = {"n_obs": float(obs.size)}

        _check_missing(obs, name, col_summary, cfg, report)

        if obs.size < 2:
            col_summary["variance"] = 0.0
            report.summary[name] = col_summary
            continue

        if not _check_variance(obs, name, col_summary, cfg, report):
            report.summary[name] = col_summary
            continue

        _check_skewness(obs, name, col_summary, cfg, report)
        _check_outliers(obs, name, col_summary, cfg, report)
        report.summary[name] = col_summary

    groups = detect_one_hot_blocks(x_arr, observed)
    if len(np.unique(groups)) < n_features:
        report.suggested_feature_groups = groups.tolist()
    report.missingness, messages = missingness_summary(observed, missing_fraction_warn)
    messages += encoding_warnings(x_arr, observed, groups, column_names)
    messages += scale_warnings(x_arr, observed, groups, column_names)
    if mcar_test:
        screen, mcar_messages = mcar_screen(x_arr, observed, groups, column_names)
        report.missingness.update(screen)
        messages += mcar_messages
    for message in messages:
        _emit(report, message, emit=cfg.emit_warnings)
    report.passed = len(report.warnings) == 0
    return report
