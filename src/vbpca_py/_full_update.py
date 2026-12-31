"""Helper functions for full VB-PCA update.

This module factors out pieces of the :func:`pca_full` implementation
to keep the main loop readable while preserving the original algorithmic
behaviour. The helpers are intentionally small and focused; shared
state is carried via simple data classes rather than long parameter
lists so that static analysis tools remain happy.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, MutableMapping, MutableSequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import scipy.sparse as sp
from numpy.linalg import LinAlgError
from scipy.linalg import cho_factor, cho_solve

from ._mean import Matrix, ProbeMatrices, subtract_mu
from ._missing import _missing_patterns
from ._monitoring import InitResult, InitShapes, init_params, log_progress
from ._noise_statistics import NoiseComplement, complement_covariance_sum
from ._remove_empty import remove_empty_entries
from ._rms import RmsConfig, compute_rms
from ._rotate import RotateParams, rotate_to_pca
from ._sparsity import _as_dense_mask
from ._types import (
    BoolArray,
    CountArray,
    DenseMask,
    Float64Array,
    IndexArray,
    InputMask,
    InputMatrix,
    MaskMatrix,
)
from .dense_update_kernels import (
    loadings_update_dense_masked_nopattern as _loadings_update_dense_masked_ext,
)
from .dense_update_kernels import (
    loadings_update_dense_no_sv as _loadings_update_dense_ext,
)
from .dense_update_kernels import (
    score_update_dense_masked_nopattern as _score_update_dense_masked_ext,
)
from .dense_update_kernels import score_update_dense_no_av as _score_update_dense_ext
from .noise_update_kernels import noise_sxv_sum as _noise_sxv_sum_ext
from .sparse_update_kernels import (
    loadings_update_sparse_nopattern as _loadings_update_sparse_ext,
)
from .sparse_update_kernels import (
    score_update_sparse_nopattern as _score_update_sparse_ext,
)

if TYPE_CHECKING:
    import numpy.typing as npt

logger = logging.getLogger(__name__)

_EPS_VAR = 1e-15  # minimum variance for numerical safety
_MAX_VA_SHRINK = 0.1  # maximum per-iteration shrinkage factor for Va
ChoFactor = tuple[Float64Array, bool]
CovarianceStore = MutableSequence[Float64Array] | Float64Array


def _has_covariances(covariances: CovarianceStore) -> bool:
    return len(covariances) > 0


def _covariance_at(covariances: CovarianceStore, idx: int) -> Float64Array:
    return np.asarray(covariances[idx], dtype=float)


def _covariances_stack(covariances: CovarianceStore) -> Float64Array:
    if isinstance(covariances, np.ndarray):
        if covariances.ndim != 3:
            msg = "covariances array must be 3-D when provided as ndarray"
            raise ValueError(msg)
        return np.asarray(covariances, dtype=np.float64)

    return np.stack(covariances, axis=0).astype(np.float64, copy=False)


def _covariances_stack_cached(
    covariances: CovarianceStore,
    cache: dict[str, Float64Array],
    key: str,
) -> Float64Array:
    if isinstance(covariances, np.ndarray):
        return _covariances_stack(covariances)

    cached = cache.get(key)
    if cached is not None:
        return cached

    stacked = _covariances_stack(covariances)
    cache[key] = stacked
    return stacked


def _covariances_list(covariances: CovarianceStore) -> list[Float64Array]:
    if isinstance(covariances, np.ndarray):
        if covariances.ndim != 3:
            msg = "covariances array must be 3-D when provided as ndarray"
            raise ValueError(msg)
        return [covariances[i, :, :] for i in range(covariances.shape[0])]

    return [np.asarray(cov, dtype=float) for cov in covariances]


def _progress_should_log(verbose: int, stride: int, current: int, total: int) -> bool:
    if verbose <= 0:
        return False
    effective_stride = max(1, stride)
    return (current % effective_stride) == 0 or current >= total


def _log_progress_if_needed(
    verbose: int,
    stride: int,
    current: int,
    total: int,
    *,
    phase: str,
) -> None:
    if not _progress_should_log(verbose, stride, current, total):
        return
    log_progress(verbose, current=current, total=total, phase=phase)


# ---------------------------------------------------------------------------
# Small state / context containers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BiasState:
    """State required for updating the bias/mean parameter."""

    mu: Float64Array
    muv: Float64Array
    noise_var: float
    vmu: float
    n_obs_row: CountArray


@dataclass(slots=True)
class CenteringState:
    """State needed when (re)centering the data and probe matrices."""

    x_data: Matrix
    x_probe: Matrix | None
    mask: MaskMatrix
    mask_probe: MaskMatrix | None


@dataclass(slots=True)
class ScoreState:
    """State required for updating scores and their covariances."""

    x_data: Matrix
    mask: MaskMatrix
    loadings: Float64Array  # A
    scores: Float64Array  # S
    loading_covariances: CovarianceStore  # Av
    score_covariances: CovarianceStore  # Sv
    pattern_index: IndexArray | None
    obs_patterns: list[list[int]]
    noise_var: float
    eye_components: Float64Array
    verbose: int
    pattern_batch_size: int = 0
    sparse_num_cpu: int = 0
    dense_num_cpu: int = 0
    dense_use_complement: bool = False
    x_csr: sp.csr_matrix | None = None
    x_csc: sp.csc_matrix | None = None
    use_python_scores: bool = False
    cov_writeback_mode: str = "python"
    log_progress_stride: int = 1
    accessor_mode: str = "legacy"


@dataclass(slots=True)
class NoiseState:
    """State required for updating the noise variance."""

    loadings: Float64Array
    scores: Float64Array
    loading_covariances: CovarianceStore
    score_covariances: CovarianceStore
    mu_variances: Float64Array
    pattern_index: IndexArray | None
    n_data: float
    noise_var: float
    sparse_num_cpu: int = 0
    complement: NoiseComplement | None = None
    statistics_mode: str = "observed"


@dataclass(slots=True)
class InitContext:
    """Context needed for initial parameter setup and centering."""

    x_data: Matrix
    x_probe: Matrix | None
    mask: MaskMatrix
    mask_probe: MaskMatrix | None
    shapes: InitShapes
    pattern_index: IndexArray | None
    n_obs_row: CountArray
    use_prior: bool
    use_postvar: bool
    opts: MutableMapping[str, object]


@dataclass(slots=True)
class HyperpriorContext:
    """Context for updating hyperpriors Va and Vmu."""

    iteration: int
    use_prior: bool
    niter_broadprior: int
    bias_enabled: bool
    mu: Float64Array
    mu_variances: Float64Array
    loadings: Float64Array
    loading_covariances: CovarianceStore
    n_features: int
    hp_va: float
    hp_vb: float
    va: Float64Array
    vmu: float
    obs_fraction: float = 1.0


@dataclass(slots=True)
class LoadingsUpdateState:
    """State for updating loadings and their covariances."""

    x_data: Matrix
    mask: MaskMatrix
    scores: Float64Array
    loading_covariances: CovarianceStore
    score_covariances: CovarianceStore
    pattern_index: IndexArray | None
    va: Float64Array
    noise_var: float
    verbose: int
    sparse_num_cpu: int = 0
    dense_num_cpu: int = 0
    dense_use_complement: bool = False
    x_csr: sp.csr_matrix | None = None
    x_csc: sp.csc_matrix | None = None
    cov_writeback_mode: str = "python"
    log_progress_stride: int = 1
    accessor_mode: str = "legacy"


@dataclass(slots=True)
class RmsContext:
    """Context for recomputing RMS and (optional) probe RMS."""

    x_data: Matrix
    x_probe: Matrix | None
    mask: MaskMatrix
    mask_probe: MaskMatrix | None
    n_data: float
    n_probe: int
    loadings: Float64Array
    scores: Float64Array
    num_cpu: int


@dataclass(slots=True)
class RotationContext:
    """Context for final PCA-style rotation."""

    loadings: Float64Array
    loading_covariances: CovarianceStore
    scores: Float64Array
    score_covariances: CovarianceStore
    mu: Float64Array
    pattern_index: IndexArray | None
    obs_patterns: list[list[int]]
    bias_enabled: bool


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def _prepare_data(
    x: InputMatrix,
    opts: MutableMapping[str, object],
    *,
    mask_override: InputMask | None = None,
) -> tuple[Matrix, Matrix | None, MaskMatrix | None, int, int, IndexArray, IndexArray]:
    """Copy input, apply probe handling, and remove empty rows/cols.

    Refuse preparation that would discard observed probe entries.

    Returns:
        Data, probe data, original shapes, and kept row/col indices.

    """
    x_probe_opt = opts.get("xprobe", None)

    if sp.issparse(x):
        x_data: Matrix = sp.csr_matrix(x)
    else:
        # The previous array(...).copy() ended in C order. Retain that layout
        # and input ownership with one allocation, including dtype conversion.
        x_data = np.array(x, dtype=float, copy=True, order="C")

    x_probe = _coerce_probe(x_probe_opt, sparse_input=sp.issparse(x_data))

    n_features_original, n_samples_original = x_data.shape

    mask_clean: MaskMatrix | None = None
    if mask_override is not None:
        mask_clean = (
            mask_override
            if sp.isspmatrix(mask_override)
            else np.asarray(mask_override, dtype=bool)
        )

    x_data, mask_clean = _exclude_probe_from_training(
        x_data,
        x_probe,
        mask_clean,
        compat_mode=str(opts.get("compat_mode", "strict_legacy")),
    )

    original_probe = x_probe
    x_data, x_probe, row_idx, col_idx, init_opt = remove_empty_entries(
        x_data,
        x_probe,
        opts["init"],
        compat_mode=str(opts.get("compat_mode", "strict_legacy")),
        mask=mask_clean,
    )
    _require_retained_probe_observations(original_probe, x_probe)
    # Carry updated init option forward.
    opts["init"] = init_opt

    if mask_clean is not None:
        if sp.isspmatrix(mask_clean):
            mask_clean = sp.csr_matrix(mask_clean)[row_idx[:, None], col_idx]
        else:
            mask_clean = cast(
                "DenseMask", np.asarray(mask_clean)[np.ix_(row_idx, col_idx)]
            )

    return (
        x_data,
        x_probe,
        mask_clean,
        n_features_original,
        n_samples_original,
        row_idx,
        col_idx,
    )


def _require_retained_probe_observations(
    original: Matrix | None, retained: Matrix | None
) -> None:
    """Refuse incomplete probe diagnostics after training-axis preparation.

    Unchanged axes return the original probe object, so valid common paths
    need no additional scan. Stored zeros count as observations; NaNs do not.
    This also guards historical sparse sum-based axis removal.

    Raises:
        ValueError: Preparation removed an observed probe feature or sample.
    """
    if original is None or retained is original:
        return
    if _probe_observation_count(original) != _probe_observation_count(retained):
        msg = (
            "Probe entries would be discarded by empty-axis removal; "
            "each probe feature/sample must remain in training"
        )
        raise ValueError(msg)


def _probe_observation_count(probe: Matrix | None) -> int:
    """Count observed probe cells without densifying sparse input.

    Returns:
        Non-NaN stored entries or non-NaN dense cells, including numeric zeros.
    """
    if probe is None:
        return 0
    values = sp.csr_matrix(probe).data if sp.issparse(probe) else probe
    return int(values.size - np.count_nonzero(np.isnan(values)))


def _coerce_probe(probe: object, *, sparse_input: bool) -> Matrix | None:
    """Copy a non-empty probe while enforcing the input's storage format.

    Returns:
        The copied probe, or ``None`` when no non-empty probe was supplied.

    Raises:
        ValueError: If the probe and input use different storage formats.
    """
    if probe is None:
        return None
    if sp.issparse(probe):
        if not sparse_input:
            msg = "x_probe must be dense when x is dense"
            raise ValueError(msg)
        probe_sparse = sp.csr_matrix(cast("sp.csr_matrix", probe), copy=True)
        return probe_sparse if probe_sparse.nnz else None
    if sparse_input:
        msg = "x_probe must be sparse when x is sparse"
        raise ValueError(msg)
    probe_array = np.asarray(probe, dtype=float)
    return probe_array.copy() if probe_array.size else None


def _probe_mask(x_probe: Matrix) -> MaskMatrix:
    """Return an observation mask for a dense or sparse probe matrix."""
    if sp.issparse(x_probe):
        mask_probe = sp.csr_matrix(x_probe, copy=True)
        mask_probe.data = np.ones(mask_probe.nnz, dtype=bool)
        return mask_probe
    dense_mask: npt.NDArray[np.bool_] = ~np.isnan(np.asarray(x_probe, dtype=float))
    return dense_mask


def _exclude_probe_from_training(
    x_data: Matrix,
    x_probe: Matrix | None,
    mask: MaskMatrix | None,
    *,
    compat_mode: str = "strict_legacy",
) -> tuple[Matrix, MaskMatrix | None]:
    """Remove probe positions from training data and an optional mask.

    An explicit probe is authoritative: even when the caller passes the
    unsplit data or an observation mask that still contains probe positions,
    those entries must not be visible to the fit.

    Returns:
        Training data and mask with every probe position excluded.

    Raises:
        ValueError: If data, probe, and mask shapes or sparse formats disagree.
    """
    if x_probe is None:
        return x_data, mask
    if x_probe.shape != x_data.shape:
        msg = "x_probe must have the same shape as x"
        raise ValueError(msg)

    if sp.issparse(x_data):
        return _exclude_sparse_probe(
            x_data,
            x_probe,
            mask,
            preserve_zeros=compat_mode.strip().lower() == "modern",
        )
    return _exclude_dense_probe(x_data, x_probe, mask)


def _exclude_sparse_probe(
    x_data: Matrix,
    x_probe: Matrix,
    mask: MaskMatrix | None,
    *,
    preserve_zeros: bool = False,
) -> tuple[sp.csr_matrix, MaskMatrix | None]:
    """Remove sparse probe coordinates from sparse training inputs.

    Returns:
        Sparse training data and its optional updated observation mask.

    Raises:
        ValueError: If the probe is dense or the mask shape is invalid.
    """
    if not sp.issparse(x_probe):
        msg = "x_probe must be sparse when x is sparse"
        raise ValueError(msg)
    probe_sparse = sp.csr_matrix(_probe_mask(x_probe), dtype=bool)
    data_sparse = sp.csr_matrix(x_data, copy=True)
    if preserve_zeros:
        coordinates = data_sparse.tocoo(copy=False)
        heldout = np.asarray(
            probe_sparse[coordinates.row, coordinates.col], dtype=bool
        ).ravel()
        data_sparse = _filter_csr_entries(data_sparse, ~heldout)
    else:
        data_sparse -= data_sparse.multiply(probe_sparse)
        data_sparse.eliminate_zeros()

    if mask is None:
        return data_sparse, None
    if sp.issparse(mask):
        mask_out = sp.csr_matrix(mask, dtype=bool, copy=True)
        _validate_mask_shape(mask_out, x_data)
        mask_out -= mask_out.multiply(probe_sparse)
        mask_out.eliminate_zeros()
        return data_sparse, mask_out

    mask_arr = np.asarray(mask, dtype=bool).copy()
    _validate_mask_shape(mask_arr, x_data)
    rows, cols = probe_sparse.nonzero()
    mask_arr[rows, cols] = False
    return data_sparse, mask_arr


def _exclude_dense_probe(
    x_data: Matrix,
    x_probe: Matrix,
    mask: MaskMatrix | None,
) -> tuple[Float64Array, BoolArray | None]:
    """Remove dense probe coordinates from dense training inputs.

    Returns:
        Dense training data and its optional updated observation mask.

    Raises:
        ValueError: If the probe or mask is sparse, or the mask shape is invalid.
    """
    if sp.issparse(x_probe):
        msg = "x_probe must be dense when x is dense"
        raise ValueError(msg)
    data_arr = np.asarray(x_data, dtype=float).copy()
    probe_arr = np.asarray(_probe_mask(x_probe), dtype=bool)
    data_arr[probe_arr] = np.nan
    if mask is None:
        return data_arr, None
    if sp.issparse(mask):
        msg = "mask must be dense when x is dense"
        raise ValueError(msg)
    mask_arr = np.asarray(mask, dtype=bool).copy()
    _validate_mask_shape(mask_arr, x_data)
    mask_arr[probe_arr] = False
    return data_arr, mask_arr


def _validate_mask_shape(mask: MaskMatrix, x_data: Matrix) -> None:
    """Raise when an observation mask does not match its data matrix.

    Raises:
        ValueError: If the two shapes differ.
    """
    if mask.shape != x_data.shape:
        msg = "mask must have the same shape as x"
        raise ValueError(msg)


# -- mask helpers -------------------------------------------------------------


def _filter_csr_entries(
    matrix: sp.csr_matrix, keep: npt.NDArray[np.bool_]
) -> sp.csr_matrix:
    """Retain selected stored entries, including zero-valued observations.

    Returns:
        An owned CSR matrix with unchanged shape and retained entry values.
    """
    prefix = np.empty(matrix.nnz + 1, dtype=np.intp)
    prefix[0] = 0
    np.cumsum(keep, dtype=np.intp, out=prefix[1:])
    return sp.csr_matrix(
        (matrix.data[keep], matrix.indices[keep], prefix[matrix.indptr]),
        shape=matrix.shape,
    )


def _normalize_sparse_data(x_csr: sp.csr_matrix, compat_mode: str) -> sp.csr_matrix:
    """Normalize sparse observations in an owned CSR copy without densifying.

    Returns:
        CSR matrix with stored NaNs removed. Modern mode retains other stored
        zeros; strict-legacy mode maps them to ``eps`` before NaN removal.
    """
    x_csr = sp.csr_matrix(x_csr, copy=True)

    data = x_csr.data
    use_eps_for_zeros = compat_mode.strip().lower() == "strict_legacy"
    if use_eps_for_zeros:
        zero_mask = np.isclose(data, 0.0)
        data[zero_mask] = np.finfo(float).eps

    nan_mask = np.isnan(data)
    if nan_mask.any():
        if use_eps_for_zeros:
            data[nan_mask] = 0.0
            x_csr.eliminate_zeros()
        else:
            x_csr = _filter_csr_entries(x_csr, ~nan_mask)
    return x_csr


def _build_masks_sparse(
    x_data: Matrix,
    x_probe: Matrix | None,
    compat_mode: str,
) -> tuple[Matrix, Matrix | None, MaskMatrix, MaskMatrix | None]:
    """Build masks and normalized data for sparse inputs.

    Returns:
        Tuple of data, probe, mask, and probe mask.
    """
    x_csr = _normalize_sparse_data(sp.csr_matrix(x_data), compat_mode)
    mask_csr = x_csr.copy()
    mask_csr.data[:] = 1.0
    mask: MaskMatrix = mask_csr

    if x_probe is not None:
        if sp.issparse(x_probe):
            x_probe_csr = _normalize_sparse_data(sp.csr_matrix(x_probe), compat_mode)
            mask_probe_csr = x_probe_csr.copy()
            mask_probe_csr.data[:] = 1.0
            mask_probe = mask_probe_csr
            x_probe = x_probe_csr
        else:
            x_probe_arr = np.asarray(x_probe, dtype=float)
            x_probe = x_probe_arr
            mask_probe = (x_probe_arr != 0).astype(np.float64)
    else:
        mask_probe = None

    return x_csr, x_probe, mask, mask_probe


def _build_masks_dense(
    x_data: Matrix,
    x_probe: Matrix | None,
    compat_mode: str,
) -> tuple[Matrix, Matrix | None, MaskMatrix, MaskMatrix | None]:
    """Build masks and normalized data for dense inputs.

    Returns:
        Tuple of data, probe, mask, and probe mask.
    """
    x_arr = np.asarray(x_data, dtype=float)
    mask = ~np.isnan(x_arr)

    mode = compat_mode.strip().lower()
    use_eps_for_zeros = mode == "strict_legacy"
    eps = np.finfo(float).eps
    if use_eps_for_zeros:
        zero_mask = np.isclose(x_arr, 0.0)
        x_arr[zero_mask] = eps
    x_arr[np.isnan(x_arr)] = 0.0
    x_data = x_arr

    if x_probe is not None:
        x_probe_arr = np.asarray(x_probe, dtype=float)
        x_probe = x_probe_arr
        mask_probe = ~np.isnan(x_probe_arr)
        if use_eps_for_zeros:
            zero_mask_probe = np.isclose(x_probe_arr, 0.0)
            x_probe_arr[zero_mask_probe] = eps
        x_probe_arr[np.isnan(x_probe_arr)] = 0.0
    else:
        mask_probe = None

    return x_data, x_probe, mask, mask_probe


def _prepare_sparse_with_optional_mask(
    x_data: Matrix,
    x_probe: Matrix | None,
    mask_override: MaskMatrix | None,
    compat_mode: str,
) -> tuple[Matrix, Matrix | None, MaskMatrix, MaskMatrix | None]:
    if x_probe is not None and not sp.issparse(x_probe):
        msg = "x_probe must be sparse when x is sparse"
        raise ValueError(msg)

    if mask_override is not None:
        mask = sp.csr_matrix(mask_override)
        x_data_out = _normalize_sparse_data(sp.csr_matrix(x_data), compat_mode)
        x_probe_out = (
            _normalize_sparse_data(sp.csr_matrix(x_probe), compat_mode)
            if x_probe is not None and sp.issparse(x_probe)
            else x_probe
        )
        mask_probe = _probe_mask(x_probe_out) if x_probe_out is not None else None
        return x_data_out, x_probe_out, mask, mask_probe

    return _build_masks_sparse(x_data, x_probe, compat_mode)


def _prepare_dense_with_mask_override(
    x_data: Matrix,
    x_probe: Matrix | None,
    mask_override: MaskMatrix,
    compat_mode: str,
) -> tuple[Matrix, Matrix | None, MaskMatrix, MaskMatrix | None]:
    if sp.issparse(mask_override):
        msg = "mask must be dense when x is dense"
        raise ValueError(msg)

    mask_arr = np.asarray(mask_override, dtype=bool)
    x_arr = np.asarray(x_data, dtype=float)
    if compat_mode == "strict_legacy":
        zero_mask = np.isclose(x_arr, 0.0)
        x_arr[zero_mask] = np.finfo(float).eps
    x_arr[np.isnan(x_arr)] = 0.0

    x_probe_out: Matrix | None = None
    mask_probe: MaskMatrix | None = None
    if x_probe is not None:
        x_probe_arr = np.asarray(x_probe, dtype=float)
        mask_probe = ~np.isnan(x_probe_arr)
        if compat_mode == "strict_legacy":
            zero_mask_probe = np.isclose(x_probe_arr, 0.0)
            x_probe_arr[zero_mask_probe] = np.finfo(float).eps
        x_probe_arr[np.isnan(x_probe_arr)] = 0.0
        x_probe_out = x_probe_arr

    return x_arr, x_probe_out, mask_arr, mask_probe


def _build_masks_and_counts(
    x_data: Matrix,
    x_probe: Matrix | None,
    opts: MutableMapping[str, object],
    *,
    mask_override: MaskMatrix | None = None,
) -> tuple[
    Matrix, Matrix | None, MaskMatrix, MaskMatrix | None, CountArray, float, int
]:
    """Build missingness masks, handle NaNs/zeros, and count observations.

    Returns:
        Data, probe, masks, per-row counts, total data count, probe count.
    """
    mask: MaskMatrix
    mask_probe: MaskMatrix | None
    compat_mode = str(opts.get("compat_mode", "strict_legacy")).strip().lower()

    if sp.issparse(x_data):
        x_data, x_probe, mask, mask_probe = _prepare_sparse_with_optional_mask(
            x_data, x_probe, mask_override, compat_mode
        )
    elif mask_override is not None:
        x_data, x_probe, mask, mask_probe = _prepare_dense_with_mask_override(
            x_data, x_probe, mask_override, compat_mode
        )
    else:
        x_data, x_probe, mask, mask_probe = _build_masks_dense(
            x_data,
            x_probe,
            str(opts.get("compat_mode", "strict_legacy")),
        )

    if sp.issparse(mask):
        n_obs_row = np.array(mask.sum(axis=1)).ravel()
    else:
        mask_arr = np.asarray(mask)
        n_obs_row = np.sum(mask_arr, axis=1)
    n_data = float(np.sum(n_obs_row))

    if mask_probe is None:
        n_probe = 0
    elif sp.issparse(mask_probe):
        mask_probe_csr = sp.csr_matrix(mask_probe)
        mask_probe = mask_probe_csr
        n_probe = int(mask_probe_csr.count_nonzero())
    else:
        mask_probe_arr = np.asarray(mask_probe)
        mask_probe = cast("DenseMask", mask_probe_arr)
        n_probe = int(np.count_nonzero(mask_probe_arr))

    if n_probe == 0:
        x_probe = None
        mask_probe = None
        # Turn off early stopping if there is no probe set.
        opts["earlystop"] = 0

    return x_data, x_probe, mask, mask_probe, n_obs_row, n_data, n_probe


def _observed_indices(x_data: Matrix) -> tuple[IndexArray, IndexArray]:
    """Return indices of observed entries in ``x_data``."""
    if isinstance(x_data, sp.csr_matrix):
        i_idx_sparse, j_idx_sparse = x_data.nonzero()
        return np.asarray(i_idx_sparse, dtype=np.intp), np.asarray(
            j_idx_sparse, dtype=np.intp
        )

    x_arr = np.asarray(x_data)
    i_idx_dense, j_idx_dense = np.nonzero(x_arr)
    return np.asarray(i_idx_dense, dtype=np.intp), np.asarray(
        j_idx_dense, dtype=np.intp
    )


def _observed_indices_with_mode(
    x_data: Matrix,
    mask: MaskMatrix,
    compat_mode: str,
) -> tuple[IndexArray, IndexArray]:
    """Return observed indices according to compatibility mode.

    In ``strict_legacy`` mode this matches historical nonzero semantics.
    In ``modern`` mode this uses the explicit observation mask for dense and
    sparse inputs, retaining observed zeros independently of data values.
    """
    mode = compat_mode.strip().lower()
    if mode == "modern":
        if sp.issparse(mask):
            rows, columns = mask.nonzero()
            return np.asarray(rows, dtype=np.intp), np.asarray(columns, dtype=np.intp)
        mask_arr = np.asarray(mask, dtype=bool)
        dense_rows, dense_columns = np.nonzero(mask_arr)
        return np.asarray(dense_rows, dtype=np.intp), np.asarray(
            dense_columns, dtype=np.intp
        )
    return _observed_indices(x_data)


def _patterns_from_csc(
    mask_csc: sp.csc_matrix,
) -> tuple[int, list[list[int]], IndexArray]:
    """Group sample columns with matching observed rows without densifying.

    Returns:
        Pattern count, sample-column groups, and column-to-pattern map.
    """
    pattern_to_id: dict[tuple[int, ...], int] = {}
    obs_patterns: list[list[int]] = []
    pattern_index = np.empty(mask_csc.shape[1], dtype=int)

    for col in range(mask_csc.shape[1]):
        start, end = mask_csc.indptr[col : col + 2]
        rows_tuple = tuple(mask_csc.indices[start:end].tolist())
        pid = pattern_to_id.get(rows_tuple)
        if pid is None:
            pid = len(pattern_to_id)
            pattern_to_id[rows_tuple] = pid
            obs_patterns.append([])
        obs_patterns[pid].append(col)
        pattern_index[col] = pid

    return len(obs_patterns), obs_patterns, pattern_index


def _missing_patterns_info(
    mask: MaskMatrix,
    opts: MutableMapping[str, object],
    n_samples: int,
) -> tuple[int, list[list[int]], IndexArray | None]:
    """Compute missingness-pattern information and Isv mapping.

    Returns:
        Number of patterns, pattern lists, and optional pattern index map.
    """
    auto_patterns = bool(opts.get("auto_pattern_masked", 0))
    if opts.get("uniquesv") or auto_patterns:
        if isinstance(mask, sp.csr_matrix):
            n_patterns, obs_patterns, pattern_index = _patterns_from_csc(mask.tocsc())
            if not (auto_patterns and n_patterns == 1):
                return n_patterns, obs_patterns, pattern_index
            auto_patterns = False
        else:
            mask_arr = np.asarray(mask, dtype=bool)
            if auto_patterns and np.all(mask_arr):
                auto_patterns = False
            if opts.get("uniquesv") or auto_patterns:
                n_patterns, obs_patterns, isv = _missing_patterns(mask_arr)
                return int(n_patterns), obs_patterns, np.array(isv, dtype=int)

    n_patterns_default = n_samples
    obs_patterns_default: list[list[int]] = []
    return n_patterns_default, obs_patterns_default, None


# ---------------------------------------------------------------------------
# Parameter initialisation
# ---------------------------------------------------------------------------


def _initialize_parameters(
    ctx: InitContext,
) -> tuple[
    Float64Array,
    Float64Array,
    Float64Array,
    float,
    list[Float64Array],
    list[Float64Array],
    Float64Array,
    Float64Array,
    float,
    Matrix,
    Matrix | None,
]:
    """Initialize loadings, scores, mu, V, Av, Sv, Muv, Va, Vmu and center data.

    Returns:
        Initialized parameters and centered data/probe matrices.
    """
    # Seed from the user-controllable random_state option. Both the
    # "random" sentinel string and an omitted/None init normalize to "no
    # fixture" inside init_params -> _normalize_init (empty dict), so both
    # draw from this rng for any field a real fixture (mapping or .mat
    # path) doesn't supply. random_state=None (default) yields fresh
    # entropy each call, matching sklearn's random_state convention.
    init_value = cast("str | Mapping[str, object] | None", ctx.opts.get("init"))
    random_state = cast(
        "int | np.random.Generator | None", ctx.opts.get("random_state")
    )
    init_result: InitResult = init_params(
        init_value,
        ctx.shapes,
        score_pattern_index=ctx.pattern_index,
        rng=np.random.default_rng(random_state),
    )
    loadings = init_result.a
    scores = init_result.s
    mu = init_result.mu.reshape(-1, 1)
    noise_var = float(init_result.v)
    loading_covariances = init_result.av
    score_covariances = init_result.sv
    mu_variances: Float64Array = init_result.muv.reshape(-1, 1)

    # Priors on loadings and mu
    va_init = float(cast("float", ctx.opts.get("va_init", 1000.0)))
    if ctx.use_prior:
        va = np.full(ctx.shapes.n_components, va_init, dtype=float)
        vmu = va_init
    else:
        va = np.full(ctx.shapes.n_components, np.inf, dtype=float)
        vmu = float("inf")

    # MAP / PPCA: disable posterior variances if needed
    if not ctx.use_postvar:
        mu_variances = np.array([], dtype=float)
        loading_covariances = []

    if not bool(ctx.opts.get("bias", 1)):
        mu_variances = np.array([], dtype=float)
        vmu = 0.0

    mu = _initial_mean(ctx, mu)

    # Initial centering using subtract_mu helper.
    x_data_centered, x_probe_centered = subtract_mu(
        mu,
        ctx.x_data,
        ctx.mask,
        probe=(
            ProbeMatrices(x=ctx.x_probe, mask=ctx.mask_probe)
            if ctx.x_probe is not None and ctx.mask_probe is not None
            else None
        ),
        update_bias=bool(ctx.opts.get("bias", 1)),
    )

    return (
        loadings,
        scores,
        mu,
        noise_var,
        loading_covariances,
        score_covariances,
        mu_variances,
        va,
        vmu,
        x_data_centered,
        x_probe_centered,
    )


def _initial_mean(ctx: InitContext, mu: Float64Array) -> Float64Array:
    """Resolve an omitted feature mean before the first centering operation.

    Returns:
        The supplied mean or the existing observed-row-mean initialization.
    """
    # Initialize mu from data if empty
    if mu.size == 0:
        if bool(ctx.opts.get("bias", 1)):
            if sp.issparse(ctx.x_data):
                mu_num = np.array(ctx.x_data.sum(axis=1)).ravel()
            else:
                x_dense = np.asarray(ctx.x_data, dtype=float)
                mask_dense = np.asarray(ctx.mask, dtype=bool)
                mu_num = np.sum(np.where(mask_dense, x_dense, 0.0), axis=1)
            # Avoid division by zero: rows with no observations get zero mean.
            with np.errstate(divide="ignore", invalid="ignore"):
                mu_vec = np.divide(
                    mu_num,
                    ctx.n_obs_row,
                    out=np.zeros_like(mu_num, dtype=float),
                    where=ctx.n_obs_row > 0,
                )
            mu = mu_vec.reshape(-1, 1)
        else:
            mu = np.zeros((ctx.shapes.n_features, 1), dtype=float)

    return mu


def _update_hyperpriors(ctx: HyperpriorContext) -> tuple[Float64Array, float]:
    """Update Va and Vmu after a broad-prior warmup period.

    When data are missing the effective evidence for each loading column is
    reduced.  We scale the denominator by ``obs_fraction`` (observed entries /
    total entries) so the ARD prior does not over-prune components on blocks
    with a high fraction of missing values.

    Returns:
        Updated ``va`` and ``vmu`` hyperpriors.
    """
    if not ctx.use_prior or ctx.iteration <= ctx.niter_broadprior:
        return ctx.va, ctx.vmu

    denom = float(ctx.n_features + 2.0 * ctx.hp_vb) / max(ctx.obs_fraction, _EPS_VAR)

    vmu = ctx.vmu
    if ctx.bias_enabled:
        vmu_val = float(np.sum(ctx.mu**2))
        if ctx.mu_variances.size > 0:
            vmu_val += float(np.sum(ctx.mu_variances))
        vmu = max((vmu_val + 2.0 * ctx.hp_va) / denom, _EPS_VAR)

    va_new = np.sum(ctx.loadings**2, axis=0)
    if _has_covariances(ctx.loading_covariances):
        for row_cov in ctx.loading_covariances:
            va_new += np.diag(row_cov)

    va_new = (va_new + 2.0 * ctx.hp_va) / denom
    va_new = np.maximum(va_new, _EPS_VAR)
    va_new = np.maximum(va_new, ctx.va * _MAX_VA_SHRINK)

    return va_new, vmu


def _row_sums(err_mx: Float64Array | sp.spmatrix) -> Float64Array:
    if sp.issparse(err_mx):
        err_sparse = (
            err_mx
            if isinstance(err_mx, sp.csr_matrix)
            else sp.csr_matrix(cast("sp.csr_matrix", err_mx))
        )
        return np.asarray(err_sparse.sum(axis=1), dtype=np.float64).ravel()
    dense_sums: npt.NDArray[np.float64] = np.sum(
        np.asarray(err_mx, dtype=float), axis=1
    )
    return dense_sums


# ---------------------------------------------------------------------------
# Bias / mean update
# ---------------------------------------------------------------------------


def _update_bias(
    *,
    bias_enabled: bool,
    bias_state: BiasState,
    err_mx: Float64Array | sp.spmatrix,
    centering: CenteringState,
) -> tuple[BiasState, CenteringState]:
    """Bias / mean update, including in-place centering of x / x_probe.

    Returns:
        Updated bias state and centering state.
    """
    if not bias_enabled:
        return bias_state, centering

    mu = bias_state.mu
    mu_variances = bias_state.muv
    noise_var = float(bias_state.noise_var)
    vmu = float(bias_state.vmu)
    n_obs_row = bias_state.n_obs_row

    # Safe d_mu: zero update where no observations.
    err_sum_rows = _row_sums(err_mx)

    with np.errstate(divide="ignore", invalid="ignore"):
        d_mu = np.divide(
            err_sum_rows,
            n_obs_row,
            out=np.zeros_like(n_obs_row, dtype=float),
            where=n_obs_row > 0,
        )

    if mu_variances.size > 0 and vmu > 0.0:
        denom = n_obs_row + noise_var / vmu
        with np.errstate(divide="ignore", invalid="ignore"):
            mu_variances = np.divide(
                noise_var,
                denom,
                out=np.zeros_like(denom, dtype=float),
                where=denom > 0,
            ).reshape(-1, 1)

    # Shrinkage factor for mu update, stable even for zero n_obs_row.
    if vmu > 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            shrink = 1.0 / (1.0 + noise_var / (n_obs_row * vmu))
        # Rows with no observations → shrink = 0
        shrink = np.where(n_obs_row > 0, shrink, 0.0)
    else:
        shrink = np.zeros_like(n_obs_row, dtype=float)
    shrink = shrink.reshape(-1, 1)

    mu_new = shrink * (mu + d_mu.reshape(-1, 1))
    d_mu_update = mu_new - mu
    mu = mu_new

    # Recentre data and probe using the updated mean increment.
    x_data_new, x_probe_new = subtract_mu(
        d_mu_update,
        centering.x_data,
        centering.mask,
        probe=(
            ProbeMatrices(x=centering.x_probe, mask=centering.mask_probe)
            if centering.x_probe is not None and centering.mask_probe is not None
            else None
        ),
        update_bias=True,
    )

    updated_bias_state = BiasState(
        mu=mu,
        muv=mu_variances,
        noise_var=noise_var,
        vmu=vmu,
        n_obs_row=n_obs_row,
    )
    updated_centering = CenteringState(
        x_data=x_data_new,
        x_probe=x_probe_new,
        mask=centering.mask,
        mask_probe=centering.mask_probe,
    )
    return updated_bias_state, updated_centering


# ---------------------------------------------------------------------------
# Score / covariance update
# ---------------------------------------------------------------------------


def _score_update_fast_dense_no_av(state: ScoreState) -> ScoreState:
    """Fast path: fully observed dense data, no loading covariances.

    Returns:
        Updated score state.
    """
    x_arr = np.asarray(state.x_data, dtype=float)
    _n_features, n_samples = x_arr.shape

    result = _score_update_dense_ext(
        x_data=np.asarray(x_arr, dtype=np.float64),
        loadings=np.asarray(state.loadings, dtype=np.float64),
        noise_var=float(state.noise_var),
        return_covariance=_has_covariances(state.score_covariances),
    )
    state.scores[:, :] = np.asarray(result["scores"], dtype=float)

    log_stride = int(getattr(state, "log_progress_stride", 1))
    cov_writeback_mode = str(getattr(state, "cov_writeback_mode", "python"))

    if _has_covariances(state.score_covariances) and "score_covariance" in result:
        cov_common = np.asarray(result["score_covariance"], dtype=float)

        if cov_writeback_mode != "python":
            state.score_covariances = [cov_common] * n_samples
            _log_progress_if_needed(
                state.verbose,
                log_stride,
                n_samples,
                n_samples,
                phase="Updating scores",
            )
            return state

        for j in range(n_samples):
            if isinstance(state.score_covariances, np.ndarray):
                state.score_covariances[j, :, :] = cov_common
            else:
                state.score_covariances[j] = cov_common
            _log_progress_if_needed(
                state.verbose,
                log_stride,
                j + 1,
                n_samples,
                phase="Updating scores",
            )
    return state


def _symmetrize(mat: Float64Array) -> Float64Array:
    return 0.5 * (mat + mat.T)


def _safe_cholesky(mat: Float64Array, eye: Float64Array) -> ChoFactor:
    mat_sym = _symmetrize(mat)
    try:
        factor = cho_factor(mat_sym, lower=True, check_finite=False)
    except LinAlgError:
        factor = cho_factor(mat_sym + _EPS_VAR * eye, lower=True, check_finite=False)
    # SciPy stub releases differ in the precision of this return annotation.
    factor_boundary: object = factor
    return cast("ChoFactor", factor_boundary)


def _csc_column_accessor(
    matrix: sp.csc_matrix,
    *,
    use_buffered: bool,
) -> Callable[[int], Float64Array]:
    data = matrix.data
    indices = matrix.indices
    indptr = matrix.indptr
    n_rows = matrix.shape[0]

    if use_buffered:
        buf = np.zeros(n_rows, dtype=float)

        def col_buffered(j: int) -> Float64Array:
            buf.fill(0.0)
            start = int(indptr[j])
            end = int(indptr[j + 1])
            if end > start:
                buf[indices[start:end]] = data[start:end]
            return buf

        return col_buffered

    def col_allocating(j: int) -> Float64Array:
        out = np.zeros(n_rows, dtype=float)
        start = int(indptr[j])
        end = int(indptr[j + 1])
        if end > start:
            out[indices[start:end]] = data[start:end]
        return out

    return col_allocating


def _csc_mask_column_accessor(
    matrix: sp.csc_matrix,
    *,
    use_buffered: bool,
) -> Callable[[int], Float64Array]:
    indices = matrix.indices
    indptr = matrix.indptr
    n_rows = matrix.shape[0]

    if use_buffered:
        buf = np.zeros(n_rows, dtype=float)

        def col_buffered(j: int) -> Float64Array:
            buf.fill(0.0)
            start = int(indptr[j])
            end = int(indptr[j + 1])
            if end > start:
                buf[indices[start:end]] = 1.0
            return buf

        return col_buffered

    def col_allocating(j: int) -> Float64Array:
        out = np.zeros(n_rows, dtype=float)
        start = int(indptr[j])
        end = int(indptr[j + 1])
        if end > start:
            out[indices[start:end]] = 1.0
        return out

    return col_allocating


def _csr_row_accessor(
    matrix: sp.csr_matrix,
    *,
    use_buffered: bool,
) -> Callable[[int], Float64Array]:
    data = matrix.data
    indices = matrix.indices
    indptr = matrix.indptr
    n_cols = matrix.shape[1]

    if use_buffered:
        buf = np.zeros(n_cols, dtype=float)

        def row_buffered(i: int) -> Float64Array:
            buf.fill(0.0)
            start = int(indptr[i])
            end = int(indptr[i + 1])
            if end > start:
                buf[indices[start:end]] = data[start:end]
            return buf

        return row_buffered

    def row_allocating(i: int) -> Float64Array:
        out = np.zeros(n_cols, dtype=float)
        start = int(indptr[i])
        end = int(indptr[i + 1])
        if end > start:
            out[indices[start:end]] = data[start:end]
        return out

    return row_allocating


def _csr_mask_row_accessor(
    matrix: sp.csr_matrix,
    *,
    use_buffered: bool,
) -> Callable[[int], Float64Array]:
    indices = matrix.indices
    indptr = matrix.indptr
    n_cols = matrix.shape[1]

    if use_buffered:
        buf = np.zeros(n_cols, dtype=float)

        def row_buffered(i: int) -> Float64Array:
            buf.fill(0.0)
            start = int(indptr[i])
            end = int(indptr[i + 1])
            if end > start:
                buf[indices[start:end]] = 1.0
            return buf

        return row_buffered

    def row_allocating(i: int) -> Float64Array:
        out = np.zeros(n_cols, dtype=float)
        start = int(indptr[i])
        end = int(indptr[i + 1])
        if end > start:
            out[indices[start:end]] = 1.0
        return out

    return row_allocating


def _dense_column_accessor(arr: Float64Array) -> Callable[[int], Float64Array]:
    def _col(j: int) -> Float64Array:
        return np.asarray(arr[:, j], dtype=float)

    return _col


def _dense_mask_column_accessor(arr: DenseMask) -> Callable[[int], DenseMask]:
    def _col(j: int) -> DenseMask:
        return arr[:, j]

    return _col


def _dense_row_accessor(arr: Float64Array) -> Callable[[int], Float64Array]:
    def _row(i: int) -> Float64Array:
        return np.asarray(arr[i, :], dtype=float)

    return _row


def _dense_mask_row_accessor(arr: DenseMask) -> Callable[[int], DenseMask]:
    def _row(i: int) -> DenseMask:
        return arr[i, :]

    return _row


def _score_accessors(
    state: ScoreState,
) -> tuple[Callable[[int], Float64Array], Callable[[int], DenseMask], int]:
    accessor_mode = str(getattr(state, "accessor_mode", "legacy"))
    use_buffered = (
        accessor_mode == "buffered"
        and int(getattr(state, "pattern_batch_size", 0)) <= 1
    )

    if sp.issparse(state.x_data):
        x_csc = state.x_csc if state.x_csc is not None else sp.csc_matrix(state.x_data)
        x_col = _csc_column_accessor(x_csc, use_buffered=use_buffered)

    else:
        x_arr = np.asarray(state.x_data, dtype=float)
        x_col = _dense_column_accessor(x_arr)

    if sp.issparse(state.mask):
        mask_csc = sp.csc_matrix(state.mask)
        mask_col: Callable[[int], DenseMask] = _csc_mask_column_accessor(
            mask_csc, use_buffered=use_buffered
        )

    else:
        mask_arr = _as_dense_mask(state.mask)
        mask_col = _dense_mask_column_accessor(mask_arr)

    return x_col, mask_col, int(state.x_data.shape[1])


def _score_cholesky(
    state: ScoreState, mask_col: DenseMask
) -> tuple[ChoFactor, Float64Array, Float64Array]:
    loadings_masked = mask_col[:, None] * state.loadings
    psi = loadings_masked.T @ loadings_masked + state.noise_var * state.eye_components

    if _has_covariances(state.loading_covariances):
        observed_rows = np.where(mask_col > 0)[0]
        for row_index in observed_rows:
            psi += _covariance_at(state.loading_covariances, int(row_index))

    cho = _safe_cholesky(psi, state.eye_components)
    sv_pattern = state.noise_var * cho_solve(
        cho,
        state.eye_components,
        check_finite=False,
    )
    return cho, loadings_masked, sv_pattern


def _update_scores_for_columns(  # noqa: PLR0913
    state: ScoreState,
    cols: list[int],
    x_col: Callable[[int], Float64Array],
    mask_col: Callable[[int], DenseMask],
    cov_index: int,
    *,
    batch_size: int = 0,
) -> None:
    mask_vec = mask_col(cols[0])
    cho, loadings_masked, sv_pattern = _score_cholesky(
        state,
        mask_vec,
    )
    if isinstance(state.score_covariances, np.ndarray):
        state.score_covariances[cov_index, :, :] = sv_pattern
    else:
        state.score_covariances[cov_index] = sv_pattern

    if batch_size <= 1:
        for j_idx in cols:
            rhs = loadings_masked.T @ x_col(j_idx)
            state.scores[:, j_idx] = cho_solve(cho, rhs, check_finite=False)
        return

    for start in range(0, len(cols), batch_size):
        block = cols[start : start + batch_size]
        x_block = np.column_stack([x_col(j_idx) for j_idx in block])
        rhs_block = loadings_masked.T @ x_block
        solved = cho_solve(cho, rhs_block, check_finite=False)
        state.scores[:, block] = solved


def _score_update_general_no_patterns(state: ScoreState) -> ScoreState:
    """General score update when there is no pattern sharing.

    Returns:
        Updated score state.
    """
    if not sp.issparse(state.x_data) and not sp.issparse(state.mask):
        return _score_update_general_dense_ext(state)

    x_col, mask_col, n_samples = _score_accessors(state)
    has_cov = _has_covariances(state.score_covariances)
    log_stride = int(getattr(state, "log_progress_stride", 1))
    cho_cache: dict[bytes, tuple[ChoFactor, Float64Array, Float64Array]] = {}

    for j in range(n_samples):
        mask_vec = mask_col(j)
        cached = cho_cache.get(mask_vec.tobytes())
        if cached is None:
            cho, loadings_masked, sv_pattern = _score_cholesky(state, mask_vec)
            cho_cache[mask_vec.tobytes()] = (cho, loadings_masked, sv_pattern)
        else:
            cho, loadings_masked, sv_pattern = cached

        rhs = loadings_masked.T @ x_col(j)
        state.scores[:, j] = cho_solve(cho, rhs, check_finite=False)

        if has_cov:
            sv_out = np.array(sv_pattern, copy=True)
            if isinstance(state.score_covariances, np.ndarray):
                state.score_covariances[j, :, :] = sv_out
            else:
                state.score_covariances[j] = sv_out

        _log_progress_if_needed(
            state.verbose,
            log_stride,
            j + 1,
            n_samples,
            phase="Updating scores",
        )

    cov_mode = str(getattr(state, "cov_writeback_mode", "python"))
    has_cov = _has_covariances(state.score_covariances)
    if cov_mode != "python" and has_cov:
        if isinstance(state.score_covariances, np.ndarray):
            state.score_covariances = np.asarray(state.score_covariances, dtype=float)
        else:
            state.score_covariances = _covariances_stack(state.score_covariances)
    elif cov_mode == "python" and isinstance(state.score_covariances, np.ndarray):
        state.score_covariances = _covariances_list(state.score_covariances)

    return state


def _score_update_sparse_no_patterns(state: ScoreState) -> ScoreState:
    """Sparse-native score update for pattern-free branch.

    Uses CSC index/value arrays directly to avoid constructing dense
    per-column vectors in the inner loop.

    Returns:
        Updated score state.
    """
    x_csc = state.x_csc if state.x_csc is not None else sp.csc_matrix(state.x_data)
    _score_update_sparse_ext_apply(state, x_csc)
    return state


def _score_update_with_patterns(state: ScoreState) -> ScoreState:
    """Score update when multiple columns share covariance patterns.

    Returns:
        Updated score state.
    """
    x_col, mask_col, _ = _score_accessors(state)

    log_stride = int(getattr(state, "log_progress_stride", 1))

    for pattern_index, cols in enumerate(state.obs_patterns):
        if not cols:
            continue

        _update_scores_for_columns(
            state,
            cols=cols,
            x_col=x_col,
            mask_col=mask_col,
            cov_index=pattern_index,
            batch_size=int(state.pattern_batch_size),
        )

        _log_progress_if_needed(
            state.verbose,
            log_stride,
            pattern_index + 1,
            len(state.obs_patterns),
            phase="Updating scores (patterns)",
        )

    return state


def _dense_mask_is_fully_observed(mask: MaskMatrix) -> bool:
    """Inspect a dense mask without expanding boolean storage.

    Returns:
        Whether every mask value is positive, using the legacy numeric rule.
    """
    array = _as_dense_mask(mask)
    return bool(np.all(array if array.dtype == np.bool_ else array > 0))


def _update_scores(state: ScoreState) -> ScoreState:
    """Update scores and score covariances.

    Returns:
        Updated score state.
    """
    # Pattern-free branch
    if state.pattern_index is None:
        if state.use_python_scores:
            return _score_update_general_no_patterns(state)

        if sp.issparse(state.x_data) and sp.issparse(state.mask):
            return _score_update_sparse_no_patterns(state)

        if (
            not _has_covariances(state.loading_covariances)
            and not sp.issparse(state.x_data)
            and not sp.issparse(state.mask)
            and _dense_mask_is_fully_observed(state.mask)
        ):
            return _score_update_fast_dense_no_av(state)

        return _score_update_general_no_patterns(state)

    # Pattern-sharing branch
    return _score_update_with_patterns(state)


# ---------------------------------------------------------------------------
# Loadings update
# ---------------------------------------------------------------------------


def _loadings_accessors(
    state: LoadingsUpdateState,
) -> tuple[Callable[[int], Float64Array], Callable[[int], DenseMask], int]:
    accessor_mode = str(getattr(state, "accessor_mode", "legacy"))
    use_buffered = accessor_mode == "buffered"

    if sp.issparse(state.x_data):
        x_csr = state.x_csr if state.x_csr is not None else sp.csr_matrix(state.x_data)
        x_row = _csr_row_accessor(x_csr, use_buffered=use_buffered)

    else:
        x_arr = np.asarray(state.x_data, dtype=float)
        x_row = _dense_row_accessor(x_arr)

    if sp.issparse(state.mask):
        mask_csr = sp.csr_matrix(state.mask)
        mask_row: Callable[[int], DenseMask] = _csr_mask_row_accessor(
            mask_csr, use_buffered=use_buffered
        )

    else:
        mask_arr = _as_dense_mask(state.mask)
        mask_row = _dense_mask_row_accessor(mask_arr)

    return x_row, mask_row, int(state.x_data.shape[0])


def _prior_precision_matrix(va: Float64Array, noise_var: float) -> Float64Array:
    prior_prec_diag = np.zeros_like(va, dtype=float)
    finite_mask = np.isfinite(va) & (va > 0)
    prior_prec_diag[finite_mask] = noise_var / va[finite_mask]
    return np.diag(prior_prec_diag)


def _score_covariance_for_column(
    state: LoadingsUpdateState, j_idx: int
) -> Float64Array:
    if state.pattern_index is None:
        return _covariance_at(state.score_covariances, j_idx)
    return _covariance_at(state.score_covariances, int(state.pattern_index[j_idx]))


def _phi_for_row(
    mask_vec: DenseMask,
    state: LoadingsUpdateState,
    prior_prec: Float64Array,
) -> tuple[Float64Array, Float64Array]:
    scores_masked = mask_vec[None, :] * state.scores
    phi = scores_masked @ scores_masked.T + prior_prec

    if _has_covariances(state.score_covariances):
        for j_idx in np.where(mask_vec > 0)[0]:
            phi += _score_covariance_for_column(state, int(j_idx))

    return phi, scores_masked


def _loadings_update_fast_dense_no_sv(
    state: LoadingsUpdateState,
) -> tuple[
    Float64Array,
    CovarianceStore,
]:
    """Fast path: fully observed dense data, no score covariances.

    Returns:
        Updated loadings and loading covariances.

    Raises:
        ValueError: If ``x_data`` is sparse.
    """
    if sp.issparse(state.x_data):
        msg = "fast dense loadings path requires dense x_data"
        raise ValueError(msg)

    x_arr = np.asarray(state.x_data, dtype=float)

    n_features = x_arr.shape[0]

    if state.verbose == 2:
        logger.info("Updating loadings")

    prior_prec_diag = np.zeros_like(state.va, dtype=float)
    finite_mask = np.isfinite(state.va) & (state.va > 0)
    prior_prec_diag[finite_mask] = state.noise_var / state.va[finite_mask]
    prior_prec = np.diag(prior_prec_diag)

    return _loadings_update_fast_dense_ext(
        state=state,
        x_arr=x_arr,
        prior_prec=prior_prec,
        n_features=n_features,
    )


def _loadings_update_fast_dense_ext(
    state: LoadingsUpdateState,
    x_arr: Float64Array,
    prior_prec: Float64Array,
    n_features: int,
) -> tuple[Float64Array, CovarianceStore]:
    result = _loadings_update_dense_ext(
        x_data=np.asarray(x_arr, dtype=np.float64),
        scores=np.asarray(state.scores, dtype=np.float64),
        prior_prec=np.asarray(prior_prec, dtype=np.float64),
        noise_var=float(state.noise_var),
        return_covariance=_has_covariances(state.loading_covariances),
    )

    loadings = np.asarray(result["loadings"], dtype=float)
    if _has_covariances(state.loading_covariances) and "loading_covariance" in result:
        loading_cov_common = np.asarray(result["loading_covariance"], dtype=float)
    else:
        loading_cov_common = None

    log_stride = int(getattr(state, "log_progress_stride", 1))
    cov_writeback_mode = str(getattr(state, "cov_writeback_mode", "python"))

    if loading_cov_common is not None and cov_writeback_mode != "python":
        state.loading_covariances = [loading_cov_common] * n_features
        if not _progress_should_log(state.verbose, log_stride, n_features, n_features):
            return np.asarray(loadings, dtype=float), state.loading_covariances

    for i in range(n_features):
        if loading_cov_common is not None and cov_writeback_mode == "python":
            if isinstance(state.loading_covariances, np.ndarray):
                state.loading_covariances[i, :, :] = loading_cov_common
            else:
                state.loading_covariances[i] = loading_cov_common
        _log_progress_if_needed(
            state.verbose,
            log_stride,
            i + 1,
            n_features,
            phase="Updating loadings",
        )

    has_cov = _has_covariances(state.loading_covariances)
    if cov_writeback_mode != "python" and has_cov:
        if isinstance(state.loading_covariances, np.ndarray):
            state.loading_covariances = np.asarray(
                state.loading_covariances, dtype=float
            )
        else:
            state.loading_covariances = _covariances_stack(state.loading_covariances)
    elif cov_writeback_mode == "python" and isinstance(
        state.loading_covariances, np.ndarray
    ):
        state.loading_covariances = _covariances_list(state.loading_covariances)

    return np.asarray(loadings, dtype=float), state.loading_covariances


def _loadings_update_general(
    state: LoadingsUpdateState,
) -> tuple[
    Float64Array,
    CovarianceStore,
]:
    """General loading update, including masks and score covariances.

    Returns:
        Updated loadings and loading covariances.
    """
    if (
        state.pattern_index is None
        and sp.issparse(state.x_data)
        and sp.issparse(state.mask)
    ):
        return _loadings_update_sparse_no_patterns(state)

    if (
        state.pattern_index is None
        and not sp.issparse(state.x_data)
        and not sp.issparse(state.mask)
    ):
        return _loadings_update_general_dense_ext(state)

    x_row, mask_row, n_features = _loadings_accessors(state)
    prior_prec = _prior_precision_matrix(state.va, state.noise_var)
    eye_components = np.eye(state.scores.shape[0])
    has_cov = _has_covariances(state.loading_covariances)

    if state.verbose == 2:
        logger.info("Updating loadings")

    loadings = np.empty((n_features, eye_components.shape[0]), dtype=float)

    # Cache factorizations for repeated mask patterns to avoid recomputing Phi.
    cho_cache: dict[bytes, tuple[ChoFactor, Float64Array, Float64Array | None]] = {}

    for i in range(n_features):
        mask_vec = mask_row(i)

        cached = cho_cache.get(mask_vec.tobytes())
        if cached is None:
            phi, scores_masked = _phi_for_row(mask_vec, state, prior_prec)
            cho = _safe_cholesky(phi, eye_components)

            cov_template: Float64Array | None = None
            if has_cov:
                cov_template = state.noise_var * cho_solve(
                    cho,
                    eye_components,
                    check_finite=False,
                )

            cho_cache[mask_vec.tobytes()] = (cho, scores_masked, cov_template)
        else:
            cho, scores_masked, cov_template = cached

        loadings[i, :] = cho_solve(
            cho,
            scores_masked @ x_row(i),
            check_finite=False,
        )

        if has_cov:
            if isinstance(state.loading_covariances, np.ndarray):
                state.loading_covariances[i, :, :] = (
                    np.array(cov_template, copy=True)
                    if cached is not None and cov_template is not None
                    else state.noise_var
                    * cho_solve(
                        cho,
                        eye_components,
                        check_finite=False,
                    )
                )
            else:
                state.loading_covariances[i] = (
                    np.array(cov_template, copy=True)
                    if cached is not None and cov_template is not None
                    else state.noise_var
                    * cho_solve(
                        cho,
                        eye_components,
                        check_finite=False,
                    )
                )

        _log_progress_if_needed(
            state.verbose,
            int(getattr(state, "log_progress_stride", 1)),
            i + 1,
            n_features,
            phase="Updating loadings",
        )

    return loadings, state.loading_covariances


def _loadings_update_sparse_no_patterns(
    state: LoadingsUpdateState,
) -> tuple[
    Float64Array,
    CovarianceStore,
]:
    """Sparse-native loadings update for pattern-free branch.

    Uses CSR index/value arrays directly to avoid constructing dense
    per-row vectors in the inner loop.

    Returns:
        Updated loadings and loading covariances.
    """
    x_csr = state.x_csr if state.x_csr is not None else sp.csr_matrix(state.x_data)
    loadings = _loadings_update_sparse_ext_apply(state, x_csr)

    cov_mode = str(getattr(state, "cov_writeback_mode", "python"))
    has_cov = _has_covariances(state.loading_covariances)
    if cov_mode != "python" and has_cov:
        bulk_cov = (
            np.asarray(state.loading_covariances, dtype=float)
            if isinstance(state.loading_covariances, np.ndarray)
            else _covariances_stack(state.loading_covariances)
        )
        return loadings, bulk_cov

    if cov_mode == "python" and isinstance(state.loading_covariances, np.ndarray):
        state.loading_covariances = _covariances_list(state.loading_covariances)

    return loadings, state.loading_covariances


def _score_update_sparse_ext_apply(state: ScoreState, x_csc: sp.csc_matrix) -> None:
    has_loading_covariances = _has_covariances(state.loading_covariances)
    return_score_covariances = _has_covariances(state.score_covariances)
    cov_mode = str(getattr(state, "cov_writeback_mode", "python"))

    cov_cache: dict[str, Float64Array] = {}

    av_arg: Float64Array | None
    if has_loading_covariances:
        av_arg = _covariances_stack_cached(state.loading_covariances, cov_cache, "av")
    else:
        av_arg = None

    result = _score_update_sparse_ext(
        x_data=x_csc.data.astype(np.float64, copy=False),
        x_indices=x_csc.indices.astype(np.int32, copy=False),
        x_indptr=x_csc.indptr.astype(np.int32, copy=False),
        loadings=np.asarray(state.loadings, dtype=np.float64),
        loading_covariances=av_arg,
        noise_var=float(state.noise_var),
        return_covariances=return_score_covariances,
        num_cpu=int(state.sparse_num_cpu),
    )

    scores_arr = np.asarray(result["scores"], dtype=float)
    state.scores[:, :] = scores_arr

    if return_score_covariances and "score_covariances" in result:
        score_covariances_arr = np.asarray(result["score_covariances"], dtype=float)
        if cov_mode != "python":
            state.score_covariances = score_covariances_arr
        else:
            state.score_covariances = [
                score_covariances_arr[j, :, :]
                for j in range(score_covariances_arr.shape[0])
            ]

    if state.verbose == 2:
        logger.info("Updating scores")


def _score_update_general_dense_ext(state: ScoreState) -> ScoreState:
    x_arr = np.asarray(state.x_data, dtype=np.float64)
    mask_arr = np.asarray(state.mask, dtype=np.bool_)
    has_loading_covariances = _has_covariances(state.loading_covariances)
    return_score_covariances = _has_covariances(state.score_covariances)
    cov_mode = str(getattr(state, "cov_writeback_mode", "python"))

    cov_cache: dict[str, Float64Array] = {}

    av_arg: Float64Array | None
    if has_loading_covariances:
        av_arg = _covariances_stack_cached(state.loading_covariances, cov_cache, "av")
    else:
        av_arg = None

    result = _score_update_dense_masked_ext(
        x_data=x_arr,
        mask=mask_arr,
        loadings=np.asarray(state.loadings, dtype=np.float64),
        loading_covariances=av_arg,
        noise_var=float(state.noise_var),
        return_covariances=return_score_covariances,
        use_complement=bool(state.dense_use_complement),
        num_cpu=int(state.dense_num_cpu),
    )

    state.scores[:, :] = np.asarray(result["scores"], dtype=float)

    n_samples = x_arr.shape[1]
    if return_score_covariances and "score_covariances" in result:
        score_covariances_arr = np.asarray(result["score_covariances"], dtype=float)
        if cov_mode != "python":
            state.score_covariances = score_covariances_arr
        else:
            state.score_covariances = [
                score_covariances_arr[j, :, :]
                for j in range(score_covariances_arr.shape[0])
            ]

    log_stride = int(getattr(state, "log_progress_stride", 1))
    if cov_mode != "python":
        _log_progress_if_needed(
            state.verbose,
            log_stride,
            n_samples,
            n_samples,
            phase="Updating scores",
        )
    elif _progress_should_log(state.verbose, log_stride, 1, n_samples):
        for j in range(n_samples):
            _log_progress_if_needed(
                state.verbose,
                log_stride,
                j + 1,
                n_samples,
                phase="Updating scores",
            )

    return state


def _loadings_update_general_dense_ext(
    state: LoadingsUpdateState,
) -> tuple[Float64Array, CovarianceStore]:
    x_arr = np.asarray(state.x_data, dtype=np.float64)
    mask_arr = np.asarray(state.mask, dtype=np.bool_)
    prior_prec = _prior_precision_matrix(state.va, state.noise_var)
    has_score_covariances = _has_covariances(state.score_covariances)
    return_loading_covariances = _has_covariances(state.loading_covariances)
    cov_mode = str(getattr(state, "cov_writeback_mode", "python"))

    cov_cache: dict[str, Float64Array] = {}

    sv_arg: Float64Array | None
    if has_score_covariances:
        sv_arg = _covariances_stack_cached(state.score_covariances, cov_cache, "sv")
    else:
        sv_arg = None

    result = _loadings_update_dense_masked_ext(
        x_data=x_arr,
        mask=mask_arr,
        scores=np.asarray(state.scores, dtype=np.float64),
        score_covariances=sv_arg,
        prior_prec=np.asarray(prior_prec, dtype=np.float64),
        noise_var=float(state.noise_var),
        return_covariances=return_loading_covariances,
        use_complement=bool(state.dense_use_complement),
        num_cpu=int(state.dense_num_cpu),
    )

    loadings = np.asarray(result["loadings"], dtype=float)

    n_features = x_arr.shape[0]
    if return_loading_covariances and "loading_covariances" in result:
        loading_covariances_arr = np.asarray(result["loading_covariances"], dtype=float)
        if cov_mode != "python":
            state.loading_covariances = loading_covariances_arr
        else:
            state.loading_covariances = [
                loading_covariances_arr[i, :, :]
                for i in range(loading_covariances_arr.shape[0])
            ]

    log_stride = int(getattr(state, "log_progress_stride", 1))
    if cov_mode != "python":
        _log_progress_if_needed(
            state.verbose,
            log_stride,
            n_features,
            n_features,
            phase="Updating loadings",
        )
    elif _progress_should_log(state.verbose, log_stride, 1, n_features):
        for i in range(n_features):
            _log_progress_if_needed(
                state.verbose,
                log_stride,
                i + 1,
                n_features,
                phase="Updating loadings",
            )

    return loadings, state.loading_covariances


def _loadings_update_sparse_ext_apply(
    state: LoadingsUpdateState,
    x_csr: sp.csr_matrix,
) -> Float64Array:
    has_score_covariances = _has_covariances(state.score_covariances)
    return_loading_covariances = _has_covariances(state.loading_covariances)
    cov_mode = str(getattr(state, "cov_writeback_mode", "python"))

    cov_cache: dict[str, Float64Array] = {}

    sv_arg: Float64Array | None
    if has_score_covariances:
        sv_arg = _covariances_stack_cached(state.score_covariances, cov_cache, "sv")
    else:
        sv_arg = None

    prior_prec = _prior_precision_matrix(state.va, state.noise_var)
    result = _loadings_update_sparse_ext(
        x_data=x_csr.data.astype(np.float64, copy=False),
        x_indices=x_csr.indices.astype(np.int32, copy=False),
        x_indptr=x_csr.indptr.astype(np.int32, copy=False),
        scores=np.asarray(state.scores, dtype=np.float64),
        score_covariances=sv_arg,
        prior_prec=np.asarray(prior_prec, dtype=np.float64),
        noise_var=float(state.noise_var),
        return_covariances=return_loading_covariances,
        num_cpu=int(state.sparse_num_cpu),
    )

    loadings_arr = np.asarray(result["loadings"], dtype=float)
    loadings = loadings_arr

    if return_loading_covariances and "loading_covariances" in result:
        loading_covariances_arr = np.asarray(
            result["loading_covariances"],
            dtype=float,
        )
        if cov_mode != "python":
            state.loading_covariances = loading_covariances_arr
        else:
            state.loading_covariances = [
                loading_covariances_arr[i, :, :]
                for i in range(loading_covariances_arr.shape[0])
            ]

    if state.verbose == 2:
        logger.info("Updating loadings")

    return loadings


def _update_loadings(
    state: LoadingsUpdateState,
) -> tuple[
    Float64Array,
    CovarianceStore,
]:
    """Update loadings and loading covariances.

    Returns:
        Updated loadings and loading covariances.
    """
    sv_contrib = _has_covariances(state.score_covariances)

    if (
        state.pattern_index is None
        and sp.issparse(state.x_data)
        and sp.issparse(state.mask)
    ):
        loadings, covariances = _loadings_update_sparse_no_patterns(state)
        cov_mode = str(getattr(state, "cov_writeback_mode", "python"))
        if (
            cov_mode != "python"
            and _has_covariances(covariances)
            and not isinstance(covariances, np.ndarray)
        ):
            cov_cache: dict[str, Float64Array] = {}
            covariances = _covariances_stack_cached(covariances, cov_cache, "av")
        return loadings, covariances

    if (
        not sv_contrib
        and not sp.issparse(state.x_data)
        and not sp.issparse(state.mask)
        and _dense_mask_is_fully_observed(state.mask)
    ):
        return _loadings_update_fast_dense_no_sv(state)

    return _loadings_update_general(state)


# ---------------------------------------------------------------------------
# RMS / probe RMS
# ---------------------------------------------------------------------------


def _coerce_residual_matrix(error: Matrix) -> Matrix:
    """Return a dense array or CSR residual with a stable concrete type."""
    if sp.issparse(error):
        return error if isinstance(error, sp.csr_matrix) else sp.csr_matrix(error)
    return np.asarray(error)


def _residual_rms(error: Matrix | None, n_observed: float) -> float:
    """Compute RMS from an already masked residual matrix.

    Returns:
        Root-mean-squared residual, or NaN when no residuals are available.
    """
    count = int(n_observed)
    if error is None or count <= 0:
        return float("nan")
    if sp.issparse(error):
        values = sp.csr_matrix(error).data
    else:
        values = np.asarray(error, dtype=float)
    return float(np.sqrt(np.sum(values**2) / count))


def _recompute_rms(ctx: RmsContext) -> tuple[float, float, Matrix, Matrix | None]:
    """Recompute RMS and probe RMS after an update of loadings/scores.

    Returns:
        RMS on data, RMS on probe, data residual, and optional probe residual.
    """
    cfg_data = RmsConfig(n_observed=int(ctx.n_data), num_cpu=int(ctx.num_cpu))
    rms, err_mx_raw = compute_rms(
        ctx.x_data,
        ctx.loadings,
        ctx.scores,
        ctx.mask,
        cfg_data,
    )
    err_mx = _coerce_residual_matrix(err_mx_raw)

    probe_err_mx: Matrix | None = None
    if ctx.n_probe > 0 and ctx.x_probe is not None and ctx.mask_probe is not None:
        cfg_probe = RmsConfig(n_observed=int(ctx.n_probe), num_cpu=int(ctx.num_cpu))
        prms, probe_err_raw = compute_rms(
            ctx.x_probe,
            ctx.loadings,
            ctx.scores,
            ctx.mask_probe,
            cfg_probe,
        )
        probe_err_mx = _coerce_residual_matrix(probe_err_raw)
    else:
        prms = float("nan")

    return float(rms), float(prms), err_mx, probe_err_mx


# ---------------------------------------------------------------------------
# Noise variance update
# ---------------------------------------------------------------------------


def _update_noise_variance(
    noise_state: NoiseState,
    rms: float,
    ix: IndexArray,
    jx: IndexArray,
    hp_v: float = 0.001,
) -> tuple[NoiseState, float]:
    """Update noise variance using current posterior covariances.

    Returns:
        ``(noise_state, s_xv)`` after updating noise variance.
    """
    loadings = noise_state.loadings
    scores = noise_state.scores
    loading_covariances = noise_state.loading_covariances
    score_covariances = noise_state.score_covariances
    cov_cache: dict[str, Float64Array] = {}

    n_samples = int(scores.shape[1])
    fully_observed = int(ix.size) == (int(loadings.shape[0]) * n_samples)

    av_stack: Float64Array | None = None

    if fully_observed and _has_covariances(score_covariances):
        sv_by_col = _score_covariances_by_column(
            score_covariances,
            noise_state.pattern_index,
            n_samples,
        )
        if _has_covariances(loading_covariances):
            av_stack = _covariances_stack_cached(loading_covariances, cov_cache, "av")

        s_xv = _fully_observed_s_xv(
            noise_state=noise_state,
            sv_by_col=sv_by_col,
            n_samples=n_samples,
            av_stack=av_stack,
        )
        s_xv += (rms**2) * noise_state.n_data
        updated_state, _ = _finalize_noise_state(noise_state, s_xv, hp_v)
        updated_state.statistics_mode = "complete"
        return updated_state, s_xv

    sv_by_col = _score_covariances_by_column(
        score_covariances,
        noise_state.pattern_index,
        n_samples,
    )

    if _has_covariances(loading_covariances) and av_stack is None:
        av_stack = _covariances_stack_cached(loading_covariances, cov_cache, "av")

    sv_arr = np.stack(sv_by_col, axis=0).astype(np.float64, copy=False)
    complement_sum = complement_covariance_sum(noise_state, sv_arr, av_stack)
    if complement_sum is None:
        s_xv = float(
            _noise_sxv_sum_ext(
                ix=np.asarray(ix, dtype=np.int32),
                jx=np.asarray(jx, dtype=np.int32),
                loadings=np.asarray(loadings, dtype=np.float64),
                scores=np.asarray(scores, dtype=np.float64),
                sv_by_col=sv_arr,
                loading_covariances=av_stack,
                num_cpu=int(noise_state.sparse_num_cpu),
            )
        )
    else:
        s_xv = complement_sum

    if noise_state.mu_variances.size > 0:
        muv_term = float(np.sum(noise_state.mu_variances[ix, 0]).item())
        s_xv += muv_term

    s_xv += (rms**2) * noise_state.n_data
    updated_state, _ = _finalize_noise_state(noise_state, s_xv, hp_v)
    updated_state.statistics_mode = (
        "complement" if complement_sum is not None else "observed"
    )
    return updated_state, s_xv


def _score_covariances_by_column(
    score_covariances: CovarianceStore,
    pattern_index: IndexArray | None,
    n_samples: int,
) -> list[Float64Array]:
    if pattern_index is None:
        return _covariances_list(score_covariances)
    return [
        _covariance_at(score_covariances, int(pattern_index[j]))
        for j in range(n_samples)
    ]


def _fully_observed_s_xv(
    *,
    noise_state: NoiseState,
    sv_by_col: list[Float64Array],
    n_samples: int,
    av_stack: Float64Array | None = None,
) -> float:
    loadings = noise_state.loadings
    scores = noise_state.scores
    loading_covariances = noise_state.loading_covariances
    mu_variances = noise_state.mu_variances

    gram = loadings.T @ loadings
    sv_term = float(sum(np.trace(sv_j @ gram) for sv_j in sv_by_col))
    s_xv = sv_term

    if _has_covariances(loading_covariances):
        av_sum = np.sum(
            av_stack
            if av_stack is not None
            else _covariances_stack(loading_covariances),
            axis=0,
        )
        av_cov_term = float(np.sum(scores * (av_sum @ scores)))
        av_trace_term = float(sum(np.sum(sv_j * av_sum) for sv_j in sv_by_col))
        s_xv += av_cov_term
        s_xv += av_trace_term

    muv_term = 0.0
    if mu_variances.size > 0:
        muv_term = float(np.sum(mu_variances[:, 0]) * n_samples)
        s_xv += muv_term

    return s_xv


def _finalize_noise_state(
    noise_state: NoiseState,
    s_xv: float,
    hp_v: float,
) -> tuple[NoiseState, float]:
    v_new = (s_xv + 2.0 * hp_v) / (noise_state.n_data + 2.0 * hp_v)
    v_new = max(float(v_new), _EPS_VAR)

    updated_state = NoiseState(
        loadings=noise_state.loadings,
        scores=noise_state.scores,
        loading_covariances=noise_state.loading_covariances,
        score_covariances=noise_state.score_covariances,
        mu_variances=noise_state.mu_variances,
        pattern_index=noise_state.pattern_index,
        n_data=noise_state.n_data,
        noise_var=v_new,
        sparse_num_cpu=noise_state.sparse_num_cpu,
        complement=noise_state.complement,
    )
    return updated_state, float(s_xv)


# ---------------------------------------------------------------------------
# Final PCA rotation
# ---------------------------------------------------------------------------


def _final_rotation(
    ctx: RotationContext,
) -> tuple[
    Float64Array,
    list[Float64Array],
    Float64Array,
    list[Float64Array],
    Float64Array,
]:
    """Final PCA rotation if no iterative rotation was applied.

    Returns:
        Rotated loadings, loading covariances, scores, score covariances, and mu.
    """
    # Only pass loadings covariances if we actually maintain them.
    loading_covariances = (
        _covariances_list(ctx.loading_covariances)
        if _has_covariances(ctx.loading_covariances)
        else None
    )

    params = RotateParams(
        loading_covariances=loading_covariances,
        score_covariances=_covariances_list(ctx.score_covariances),
        isv=ctx.pattern_index,
        obscombj=ctx.obs_patterns,
        update_bias=ctx.bias_enabled,
    )

    d_mu_final, loadings_rot, av_rot, scores_rot, sv_rot = rotate_to_pca(
        ctx.loadings,
        ctx.scores,
        params,
    )

    # Ensure we always return a list for av, even if rotation used None.
    av_out: list[Float64Array] = av_rot if av_rot is not None else []

    mu_out = ctx.mu
    if ctx.bias_enabled:
        mu_out += d_mu_final

    return loadings_rot, av_out, scores_rot, sv_rot, mu_out
