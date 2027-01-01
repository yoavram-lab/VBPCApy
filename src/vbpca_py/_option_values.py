"""Scalar conversion shared by typed options and legacy keyword dictionaries.

``None`` keeps its established meaning for each option. Any other value either
converts or raises an error that names the option; an invalid value never
becomes a default.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, SupportsFloat, SupportsIndex, cast

import numpy as np

from .options import Criterion

if TYPE_CHECKING:
    from collections.abc import MutableMapping

CRITERION_NAMES: frozenset[str] = frozenset(item.value for item in Criterion)

BOOL_FIELDS = (
    "bias",
    "uniquesv",
    "auto_pattern_masked",
    "earlystop",
    "record_cost",
    "record_prior_trace",
    "rotate2pca",
    "display",
    "return_diagnostics",
    "runtime_report",
)
INT_FIELDS = {
    "maxiters": 0,
    "angle_every": 1,
    "niter_broadprior": 0,
    "patience": 1,
    "verbose": 0,
    "masked_batch_size": 0,
}
FLOAT_FIELDS = {
    "minangle": float("inf"),
    "hp_va": 0.001,
    "hp_vb": 0.001,
    "hp_v": 0.001,
    "va_init": 1000.0,
    "explained_var_gram_ratio": 4.0,
}
OPTIONAL_INTS = (
    "num_cpu",
    "num_cpu_score_update",
    "num_cpu_loadings_update",
    "num_cpu_noise_update",
    "num_cpu_rms",
    "log_progress_stride",
)
OPTIONAL_FLOATS = ("cfstop_rel", "cfstop_curv")

_NONNEGATIVE = frozenset({"maxiters", "niter_broadprior"})
_FINITE = frozenset({"hp_va", "hp_vb", "hp_v", "va_init", "explained_var_gram_ratio"})
_TRUE_TEXT = frozenset({"1", "true", "yes", "on"})
_FALSE_TEXT = frozenset({"0", "false", "no", "off"})


def _plain(value: object) -> object:
    """Unwrap text bytes and one-element arrays, such as MATLAB scalars.

    Returns:
        A Python scalar where the input holds one, otherwise the input. Masked
        elements hold no value and are returned unchanged.
    """
    if isinstance(value, np.ndarray) and value.size == 1 and not np.ma.is_masked(value):
        value = value.item()
    if isinstance(value, bytes | bytearray):
        value = value.decode(errors="replace")
    return value


def _float_value(name: str, value: object) -> float:
    if np.ma.is_masked(value):
        msg = f"{name} must be a number, got a masked value"
        raise ValueError(msg)
    try:
        result = float(cast("str | SupportsFloat | SupportsIndex", _plain(value)))
    except (TypeError, ValueError, OverflowError) as exc:
        msg = f"{name} must be a number, got {value!r}"
        raise ValueError(msg) from exc
    if math.isnan(result) or (name in _FINITE and math.isinf(result)):
        kind = "a finite number" if name in _FINITE else "a number"
        msg = f"{name} must be {kind}, got {value!r}"
        raise ValueError(msg)
    if name == "explained_var_gram_ratio" and result <= 0.0:
        msg = f"{name} must be positive, got {value!r}"
        raise ValueError(msg)
    return result


def _int_value(name: str, value: object) -> int:
    plain = _plain(value)
    if np.ma.is_masked(plain):
        msg = f"{name} must be a finite integer, got a masked value"
        raise ValueError(msg)
    try:
        result = int(cast("str | SupportsIndex", plain))
    except (TypeError, ValueError, OverflowError) as exc:
        msg = f"{name} must be a finite integer, got {value!r}"
        raise ValueError(msg) from exc
    if name in _NONNEGATIVE and result < 0:
        msg = f"{name} must be nonnegative, got {value!r}"
        raise ValueError(msg)
    return result


def _bool_value(name: str, value: object) -> bool:
    plain = _plain(value)
    if isinstance(plain, str):
        text = plain.strip().lower()
        if text in _TRUE_TEXT:
            return True
        if text in _FALSE_TEXT:
            return False
    elif isinstance(plain, bool | np.bool_ | int | float | np.number) and (
        plain == plain  # noqa: PLR0124 - NaN is the only number unequal to itself
    ):
        return bool(plain)
    msg = f"{name} must be true or false, got {value!r}"
    raise ValueError(msg)


def normalize_scalars(values: MutableMapping[str, object]) -> None:
    """Convert the scalar options present in a mapping, in place.

    ``None`` is left for the caller, which applies the option's own default.
    """
    for name in BOOL_FIELDS:
        if values.get(name) is not None:
            values[name] = _bool_value(name, values[name])
    for name in (*INT_FIELDS, *OPTIONAL_INTS):
        if values.get(name) is not None:
            values[name] = _int_value(name, values[name])
    for name in (*FLOAT_FIELDS, *OPTIONAL_FLOATS):
        if values.get(name) is not None:
            values[name] = _float_value(name, values[name])
