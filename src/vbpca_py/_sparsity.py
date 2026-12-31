"""Sparse/dense compatibility utilities to prevent unintended densification."""

from __future__ import annotations

from typing import Any, TypeGuard, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ._types import CsrOutput, DenseMask  # noqa: TC001 - runtime annotation resolution

__all__ = [
    "is_csr",
    "like_input",
    "narrow_indices",
    "to_csr",
    "validate_mask_compatibility",
]


def is_csr(x: object) -> TypeGuard[sp.csr_array]:
    """Return whether ``x`` is stored by row, as a SciPy array or matrix.

    Both have the same buffers. Internal code uses only operations that mean the
    same for both, so matrices passed to low-level functions need no conversion.
    """
    return sp.issparse(x) and cast("sp.csr_array", x).format == "csr"


def to_csr(
    x: object, dtype: type[bool | np.float64] | None = None, *, copy: bool = False
) -> sp.csr_array:
    """Return ``x`` as a CSR array, sharing its buffers when it already is CSR."""
    return narrow_indices(
        sp.csr_array(cast("Any", x), dtype=cast("Any", dtype), copy=copy)
    )


def narrow_indices(matrix: sp.csr_array) -> sp.csr_array:
    """Store the positions of an owned CSR array in 32 bits when they fit.

    NumPy coordinates are 64-bit. SciPy narrows them for matrices but not for
    arrays, which would use more memory and be converted again for each kernel.

    Returns:
        The same array.
    """
    narrow = matrix.indices.dtype == matrix.indptr.dtype == np.int32
    if not narrow and max(matrix.nnz, *matrix.shape) <= np.iinfo(np.int32).max:
        matrix.indices = matrix.indices.astype(np.int32)
        matrix.indptr = matrix.indptr.astype(np.int32)
    return matrix


def like_input(result: sp.csr_array, source: object) -> CsrOutput:
    """Return a CSR array for sparse-array input and a CSR matrix otherwise.

    Matrices keep their different meaning of ``*`` for existing callers. The
    buffers are shared, not copied.
    """
    result = narrow_indices(result)
    return result if isinstance(source, sp.sparray) else sp.csr_matrix(result)


def _as_dense_mask(mask: object) -> DenseMask:
    """Retain boolean storage while preserving legacy numeric-mask coercion.

    Shape and sparse/dense compatibility are validated by the caller. Boolean
    views can be strided or read-only; consumers must not modify them.

    Returns:
        A boolean view when possible, otherwise the historical float array.
    """
    array = np.asarray(mask)
    return array if array.dtype == np.bool_ else np.asarray(mask, dtype=float)


def _record_preflight(
    preflight: list[dict[str, object]] | None,
    *,
    context: str | None,
    reason: str,
    payload: dict[str, object],
) -> None:
    if preflight is None:
        return

    entry: dict[str, object] = {
        "check": "sparsity_policy",
        "context": context,
        "reason": reason,
    }
    entry.update(payload)
    preflight.append(entry)


def _shape(obj: object) -> tuple[int, int] | None:
    shape_attr = getattr(obj, "shape", None)
    if shape_attr is not None:
        try:
            dims = tuple(int(v) for v in shape_attr)
            if len(dims) == 2:
                return dims
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return None

    try:
        shp = tuple(np.shape(np.asarray(cast("npt.ArrayLike", obj))))
        if len(shp) == 2:
            return int(shp[0]), int(shp[1])
    except (TypeError, ValueError, AttributeError):  # pragma: no cover - defensive
        return None
    return None


def validate_mask_compatibility(  # noqa: PLR0913
    data: object,
    mask: object,
    *,
    allow_sparse_mask_for_dense: bool = False,
    allow_dense_mask_for_sparse: bool = False,
    context: str | None = None,
    preflight: list[dict[str, object]] | None = None,
) -> None:
    """Raise when data/mask sparsity or shape is incompatible.

    Args:
        data: Data matrix (dense or sparse).
        mask: Mask matrix (dense or sparse).
        allow_sparse_mask_for_dense: Permit sparse mask with dense data.
        allow_dense_mask_for_sparse: Permit dense mask with sparse data.
        context: Optional label to include in error messages.
        preflight: Optional list to receive structured rejection entries.

    Raises:
        ValueError: When sparsity or shape is incompatible.
    """
    if mask is None or data is None:
        return

    data_is_sparse = sp.issparse(data)
    mask_is_sparse = sp.issparse(mask)
    data_shape = _shape(data)
    mask_shape = _shape(mask)

    label = f" in {context}" if context else ""

    if data_is_sparse and mask_is_sparse is False and not allow_dense_mask_for_sparse:
        reason = "mask must be sparse when data is sparse"
        _record_preflight(
            preflight,
            context=context,
            reason=reason,
            payload={
                "data_is_sparse": data_is_sparse,
                "mask_is_sparse": mask_is_sparse,
                "data_shape": data_shape,
                "mask_shape": mask_shape,
            },
        )
        msg = f"{reason}{label}"
        raise ValueError(msg)

    if (not data_is_sparse) and mask_is_sparse and not allow_sparse_mask_for_dense:
        reason = "mask must be dense when data is dense"
        _record_preflight(
            preflight,
            context=context,
            reason=reason,
            payload={
                "data_is_sparse": data_is_sparse,
                "mask_is_sparse": mask_is_sparse,
                "data_shape": data_shape,
                "mask_shape": mask_shape,
            },
        )
        msg = f"{reason}{label}"
        raise ValueError(msg)

    if data_shape is None or mask_shape is None or data_shape != mask_shape:
        reason = "mask must have the same shape as data"
        _record_preflight(
            preflight,
            context=context,
            reason=reason,
            payload={
                "data_is_sparse": data_is_sparse,
                "mask_is_sparse": mask_is_sparse,
                "data_shape": data_shape,
                "mask_shape": mask_shape,
            },
        )
        msg = f"{reason}{label}"
        raise ValueError(msg)
