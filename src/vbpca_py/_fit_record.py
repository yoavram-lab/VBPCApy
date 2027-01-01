"""Starting values and the settings of one fit, for reproducible analyses."""

from __future__ import annotations

from collections import UserDict
from collections.abc import Mapping
from dataclasses import fields
from enum import Enum
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from ._option_values import CRITERION_NAMES
from ._remove_empty import _empty_initialization_value
from .options import Criterion

if TYPE_CHECKING:
    from ._solver_options import SolverOptions

#: Order in which stopping criteria are reported if ``criterion_order`` is None.
DEFAULT_CRITERION_ORDER: tuple[str, ...] = tuple(item.value for item in Criterion)


class StartingValues(UserDict[str, object]):
    """Starting values from :meth:`vbpca_py.VBPCA.starting_values`.

    A mapping with loadings ``A`` (features by components), scores ``S`` (components
    by samples), feature means ``Mu`` and the noise variance ``V``. Starting
    covariances are always identity matrices. Pass it as ``init``. The fit then keeps
    the configured ``niter_broadprior``. With another mapping, a fit holds the prior
    variances fixed for all iterations.

    Examples:
        >>> import numpy as np
        >>> from vbpca_py import VBPCA
        >>> x = np.random.default_rng(3).normal(size=(9, 4))
        >>> start = VBPCA(2, random_state=1).starting_values(x)
        >>> start["A"].shape, start["S"].shape
        ((4, 2), (2, 9))
    """


def _plain(value: object) -> object:
    """Convert an option value to one that ``json`` writes without loss.

    Returns:
        A new plain Python value. Infinite numbers become ``"inf"`` or ``"-inf"``,
        because JSON has none.
    """
    if isinstance(value, Enum):
        value = cast("object", value.value)
    elif isinstance(value, (np.ndarray, np.generic)):
        value = cast("object", value.tolist())
    if isinstance(value, Mapping):
        return {str(name): _plain(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path) or (isinstance(value, float) and not isfinite(value)):
        return str(value)
    return value


def record_settings(
    opts: SolverOptions,
    report: Mapping[str, object],
    *,
    n_components: int,
    masked: bool,
) -> dict[str, object]:
    """Describe the settings of a fit with all defaults and choices resolved.

    Returns:
        A new JSON-compatible mapping.
    """
    config = opts.config
    settings = {
        item.name: _plain(getattr(config, item.name))
        for item in fields(config)
        if item.init and item.name not in {"init", "xprobe", "random_state"}
    }
    order = list(config.criterion_order or DEFAULT_CRITERION_ORDER)
    flags = config.convergence_criteria or {}
    settings["criterion_order"] = order
    settings["convergence_criteria"] = {
        name: name in order and flags.get(name, True) for name in CRITERION_NAMES
    }
    dense = cast("Mapping[str, object]", report["dense_sufficient_statistics"])
    random_start = config.init is None or (
        isinstance(config.init, str) and config.init.lower() == "random"
    )
    noise = cast("Mapping[str, object]", report["noise_sufficient_statistics"])
    threads = cast("Mapping[str, object]", report["kernel_values"])
    if not opts.num_cpu_user_set:
        # The default is not used. ``threads`` has the numbers of the fit.
        settings["num_cpu"] = None
    settings["dense_sufficient_statistics"] = {
        "scores": dense["score_mode"],
        "loadings": dense["loading_mode"],
    }
    settings["noise_sufficient_statistics"] = (
        "complement" if noise["planned"] == "complement" else "observed"
    )
    for name in ("cov_writeback_mode", "accessor_mode", "log_progress_stride"):
        settings[name] = _plain(report[name])
    settings["threads"] = {
        name: value for name, value in threads.items() if isinstance(value, int)
    }
    seed = config.random_state
    return {
        "vbpca_py": version("vbpca_py"),
        "n_components": n_components,
        "init": "random" if random_start else "given",
        "random_state": "generator"
        if isinstance(seed, np.random.Generator)
        else _plain(seed),
        "mask": masked,
        "xprobe": config.xprobe is not None
        and not _empty_initialization_value(config.xprobe),
        **settings,
    }


__all__ = ["DEFAULT_CRITERION_ORDER", "StartingValues", "record_settings"]
