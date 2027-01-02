"""
Top-level orchestration for Variational Bayesian PCA (PCA_FULL).

This module provides :func:`vbpca_py._pca_full.pca_full`, an idiomatic Python
translation of Ilin & Raiko's PCA_FULL (JMLR 2010).

The function itself is intentionally thin: the mathematical update steps live
in helper modules (notably :mod:`vbpca_py._full_update`). If there is an API
conflict, the helper modules are authoritative.
"""

from __future__ import annotations

import contextlib
import logging
import time
import warnings
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, SupportsFloat, SupportsIndex, SupportsInt, cast

import numpy as np
import scipy.sparse as sp

from ._sparsity import is_csr
from ._types import (
    CountArray,
    Float64Array,
    IndexArray,
    InputMask,
    InputMatrix,
    MaskMatrix,
    SparseInput,
)

if TYPE_CHECKING:
    from collections.abc import MutableMapping
    from pathlib import Path

    from .results import NumericTraceKey, PhaseTimingKey

from ._converge import (
    _VALID_CRITERION_NAMES,
    ConvergenceState,
    _append_cost_value,
    _cost_trace_required,
    _log_and_check_convergence,
)
from ._expand import _add_m_cols, _add_m_rows
from ._fit_record import StartingValues, record_settings
from ._full_update import (
    BiasState,
    CenteringState,
    CovarianceStore,
    HyperpriorContext,
    InitContext,
    LoadingsUpdateState,
    NoiseState,
    RmsContext,
    RotationContext,
    ScoreState,
    _build_masks_and_counts,
    _covariances_list,
    _covariances_stack,
    _final_rotation,
    _initialize_parameters,
    _missing_patterns_info,
    _observed_indices_with_mode,
    _prepare_data,
    _prior_precision_matrix,
    _recompute_rms,
    _residual_rms,
    _update_bias,
    _update_hyperpriors,
    _update_loadings,
    _update_noise_variance,
    _update_scores,
)
from ._mean import ProbeMatrices, subtract_mu
from ._memory import (
    check_dense_output_budget,
    exceeds_budget,
    format_bytes,
    resolve_max_dense_bytes,
)
from ._monitoring import (
    InitialMonitoringInputs,
    InitShapes,
    _initial_monitoring,
    _normalize_init,
)
from ._noise_statistics import (
    NoiseComplement,
    normalize_noise_statistics,
    prepare_noise_complement,
)
from ._option_values import normalize_scalars
from ._options import _options
from ._posterior_variance import marginal_variance
from ._remove_empty import RandomStart
from ._runtime_execution import execution_pools
from ._runtime_policy import (
    DenseMaskedAutotuneInputs,
    RuntimeThreadConfig,
    RuntimeWorkloadProfile,
    SparseAutotuneInputs,
    _available_cpu_count,
    _build_dense_autotune_candidates,
    apply_runtime_policy_defaults,
    autotune_cov_writeback_mode_dense,
    autotune_cov_writeback_mode_sparse,
    autotune_dense_masked_threads,
    autotune_sparse_nopattern_threads,
    normalize_accessor_mode,
    normalize_cov_writeback_mode,
    normalize_log_progress_stride,
    resolve_profile_path,
    resolve_runtime_thread_config_with_report,
    save_autotune_profile_rule,
)
from ._solver_options import SolverOptions
from .configuration import PCAOptions, _from_normalized
from .options import (
    Algorithm,
    AngleRule,
    BiasUpdateOrder,
    CompatMode,
    CostDiagnostics,
    ExplainedVarianceSolver,
    StatisticsMode,
    VarianceUpdateOrder,
)
from .results import LearningCurve, PCAResult  # noqa: TC001 - runtime annotation resolution

logger = logging.getLogger(__name__)

Array = Float64Array
Sparse = sp.csr_array
Matrix = Array | Sparse
_ALLOWED_COMPAT_MODES = {mode.value for mode in CompatMode}
_PHASE_TIMING_KEYS: tuple[PhaseTimingKey, ...] = (
    "phase_scores_sec",
    "phase_loadings_sec",
    "phase_rms_sec",
    "phase_noise_sec",
    "phase_converge_sec",
    "phase_total_sec",
)


def _coerce_int(
    val: SupportsInt | SupportsIndex | str | bytes | bytearray | None,
    default: int = 0,
) -> int:
    """Safely coerce common int-like inputs with a fallback.

    Returns:
        Integer conversion of ``val`` when possible; ``default`` otherwise.
    """
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _int_opt(val: object, default: int = 0) -> int:
    if isinstance(
        val, (int, str, bytes, bytearray, np.integer, SupportsInt, SupportsIndex)
    ):
        return _coerce_int(val, default=default)
    return default


def _float_opt(val: object, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (bytes, bytearray)):
        try:
            return float(val.decode())
        except (TypeError, ValueError):
            return default
    try:
        return float(cast("str | SupportsFloat | SupportsIndex", val))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def pca_full(
    x: InputMatrix,
    n_components: int,
    *,
    mask: InputMask | None = None,
    options: PCAOptions | None = None,
    **kwargs: object,
) -> PCAResult:
    """Run VBPCA with full posterior covariances.

    Args:
        x: Data matrix of shape (n_features, n_samples). Dense arrays may
            contain NaNs to denote missing values. Sparse matrices store
            observed entries, including explicitly stored zeros.
        n_components: Number of latent components.
        mask: Optional observation mask matching ``x``. True entries are
            observed, including numerical zeros. Explicit probe coordinates
            are excluded from training even when selected by this mask.
            For sparse ``x``, the mask must match its stored structure.
        options: Optional typed settings. Legacy keyword options and this record
            are mutually exclusive; the separate data mask remains accepted.
        **kwargs: Options; see :func:`_build_options`. ``max_dense_bytes``
            limits the combined float64 ``Xrec``, ``Vr`` and ``Vpred`` outputs
            using the original shape (default 2,000,000,000; ``None`` disables
            the limit). Factors, covariance stores and temporary arrays are
            excluded; this is not a peak process-memory bound.
            ``cost_diagnostics="endpoint"`` evaluates only the returned
            iteration's cost, provided ``record_cost=False`` and no enabled
            stopping event consumes a cost trace. The default ``"trace"``
            preserves per-iteration recording when requested or required.
            Mutable initialization payloads are copied before preparation and
            numerical updates, including nested covariance arrays. Constructors
            and caller-owned warm starts are not modified by fitting.

    Returns:
        Ordinary dictionary matching the historical PCA_FULL API, with typed
        fields described in :mod:`vbpca_py.results`. Large diagnostic arrays
        are ``None`` when ``return_diagnostics=False``.

    Requests above ``max_dense_bytes`` raise ``ValueError`` before preparation.
    Suppressing diagnostics omits those outputs.

    Raises:
        TypeError: Options are unknown, of the wrong type, or supplied in both forms.

    Examples:
        Fit two feature rows with one latent component. This short example uses
        two iterations to demonstrate the API; it does not establish convergence.

        >>> data = np.array([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
        >>> result = pca_full(
        ...     data,
        ...     1,
        ...     maxiters=2,
        ...     niter_broadprior=0,
        ...     return_diagnostics=False,
        ...     max_dense_bytes=1,
        ...     random_state=4,
        ... )
        >>> result["A"].shape, result["S"].shape
        ((2, 1), (1, 3))
        >>> result["Xrec"] is None
        True
    """
    if options is not None and kwargs:
        msg = "Pass either options=PCAOptions(...) or legacy keyword options, not both"
        raise TypeError(msg)
    if options is not None and not isinstance(options, PCAOptions):
        msg = "options must be a PCAOptions instance"
        raise TypeError(msg)
    opts = _solver_options_from_raw(
        options.to_kwargs() if options is not None else kwargs
    )
    max_dense_bytes = resolve_max_dense_bytes(opts.config.max_dense_bytes)
    shape = np.shape(x)
    if bool(opts.config.return_diagnostics) and len(shape) == 2:
        check_dense_output_budget(
            (shape[0], shape[1]),
            max_dense_bytes,
            arrays=3,
            operation="Fit diagnostics",
        )
    use_prior, use_postvar = _select_algorithm(opts)
    _warn_if_no_post_warmup_window(opts, use_prior=use_prior)

    _own_initialization(opts)
    prepared = _prepare_problem(x, opts, mask_override=mask)
    training = _initialize_model(
        prepared=prepared,
        n_components=int(n_components),
        use_prior=use_prior,
        use_postvar=use_postvar,
        opts=opts,
    )
    training = _run_training_loop(
        prepared=prepared, training=training, use_prior=use_prior, opts=opts
    )
    training = _maybe_finalize_rotation(prepared=prepared, training=training, opts=opts)
    if str(opts.config.variance_update_order) == "post_rotation":
        _refresh_prior_variances(
            prepared=prepared, training=training, use_prior=use_prior, opts=opts
        )
    final = _restore_original_shape(prepared=prepared, training=training)
    return _pack_result(
        final,
        include_diagnostics=bool(opts.config.return_diagnostics),
        max_dense_bytes=max_dense_bytes,
        explained_var_solver=str(opts.config.explained_var_solver),
        explained_var_gram_ratio=_float_opt(
            opts.config.explained_var_gram_ratio, default=4.0
        ),
        runtime_report=(
            final.runtime_report if bool(opts.config.runtime_report) else None
        ),
        settings=record_settings(
            opts,
            final.runtime_report or {},
            n_components=int(n_components),
            masked=mask is not None,
        ),
    )


def _own_initialization(opts: SolverOptions) -> None:
    """Resolve the initialization and replace it by a copy that the fit owns."""
    # Retain the existing struct learning-curve policy before normalizing fields.
    _adjust_opts_for_explicit_init(opts)
    initialization = opts["init"]
    if initialization is not None and not (
        isinstance(initialization, str) and initialization.lower() == "random"
    ):
        # Resolve MAT files and supported structs before retained axes are known.
        initialization = _normalize_init(
            cast("str | Mapping[str, object]", initialization)
        )
    # Convert generic mappings before deepcopy (mappingproxy is not picklable).
    kind = RandomStart if isinstance(opts["init"], StartingValues) else dict
    opts["init"] = deepcopy(
        kind(initialization) if isinstance(initialization, Mapping) else initialization
    )


def draw_starting_values(
    x: InputMatrix, n_components: int, *, options: PCAOptions
) -> StartingValues:
    """Draw the values from which ``pca_full`` starts with the same arguments.

    Returns:
        Values on the original axes of ``x``. Rows and columns without observations
        are zero.

    Raises:
        ValueError: If ``options`` already has starting values.
    """
    opts = _solver_options_from_raw(options.to_kwargs())
    if opts.config.init is not None and str(opts.config.init).lower() != "random":
        msg = "init already has starting values"
        raise ValueError(msg)
    use_prior, use_postvar = _select_algorithm(opts)
    prepared = _prepare_problem(x, opts)
    model = _initialize_model(
        prepared=prepared,
        n_components=n_components,
        use_prior=use_prior,
        use_postvar=use_postvar,
        opts=opts,
    ).model
    rows = slice(None) if prepared.row_idx is None else prepared.row_idx
    columns = slice(None) if prepared.col_idx is None else prepared.col_idx
    # The memory layout decides how sums are rounded.
    fortran = model.a.flags.f_contiguous and not model.a.flags.c_contiguous
    loadings = np.zeros((prepared.n1x, n_components), order="F" if fortran else "C")
    scores = np.zeros((n_components, prepared.n2x))
    means = np.zeros((prepared.n1x, 1))
    loadings[rows] = model.a
    scores[:, columns] = model.s
    means[rows] = model.mu
    return StartingValues(A=loadings, S=scores, Mu=means, V=model.noise_var)


# ---------------------------------------------------------------------------
# Small data containers (to reduce arg lists + improve readability)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PreparedProblem:
    """Prepared data and masks for a PCA_FULL run.

    This collects the various derived arrays that are shared across update
    steps (masks, pattern index, observed indices, etc.) so we can avoid
    extremely long argument lists in orchestration helpers.
    """

    x_data: Matrix
    x_probe: Matrix | None
    mask: MaskMatrix
    mask_probe: MaskMatrix | None
    n_obs_row: CountArray
    n_data: float
    n_probe: int
    ix_obs: IndexArray
    jx_obs: IndexArray
    n_features: int
    n_samples: int
    n1x: int
    n2x: int
    row_idx: IndexArray | None
    col_idx: IndexArray | None
    n_patterns: int
    obs_patterns: list[list[int]]
    pattern_index: IndexArray | None


@dataclass(slots=True)
class ModelState:
    """Mutable float64 parameters; the fit owns these working arrays."""

    a: Float64Array
    s: Float64Array
    mu: Float64Array
    noise_var: float
    av: CovarianceStore
    sv: CovarianceStore
    muv: Float64Array
    va: Float64Array
    vmu: float


@dataclass(slots=True)
class TrainingState:
    """Mutable training state that evolves over iterations."""

    model: ModelState
    lc: LearningCurve
    dsph: dict[str, object]
    err_mx: Float64Array | SparseInput | None
    a_old: Float64Array
    time_start: float
    runtime_report: dict[str, object] | None
    sparse_view_source: Matrix | None = None
    sparse_csc: sp.csc_array | None = None
    endpoint_s_xv: float | None = None


@dataclass(slots=True)
class _ProbeBestState:
    """Best validation state observed during a probe-monitored fit."""

    rms: float
    iteration: int
    model: ModelState | None
    restore: bool
    s_xv: float | None = None


@dataclass(frozen=True, slots=True)
class FinalState:
    """Shallow immutable packaging of the final working parameters.

    Array payloads are borrowed from the completed training state. Their
    mutability is unchanged; slots/frozen fields do not imply read-only arrays.
    """

    a: Float64Array
    s: Float64Array
    mu: Float64Array
    noise_var: float
    av: CovarianceStore
    sv: CovarianceStore
    pattern_index: IndexArray | None
    muv: Float64Array
    va: Float64Array
    vmu: float
    lc: LearningCurve
    runtime_report: dict[str, object] | None


@dataclass(frozen=True, slots=True)
class IterationConfig:
    """Constant configuration used within the training loop."""

    hp_va: float
    hp_vb: float
    hp_v: float
    eye_components: Float64Array
    use_prior: bool
    rotate_each_iter: bool
    verbose: int
    num_cpu: int
    runtime_threads: RuntimeThreadConfig
    opts: SolverOptions

    def __post_init__(self) -> None:
        if not isinstance(self.opts, SolverOptions):
            object.__setattr__(self, "opts", _solver_options_from_raw(self.opts))


@dataclass(slots=True)
class IterationContext:
    """Inputs for a single training iteration."""

    iteration: int
    prepared: PreparedProblem
    training: TrainingState
    bias_state: BiasState
    centering_state: CenteringState
    cfg: IterationConfig


@dataclass(slots=True)
class _AutotuneContext:
    prepared: PreparedProblem
    training: TrainingState
    opts: SolverOptions
    workload: RuntimeWorkloadProfile
    runtime_threads: RuntimeThreadConfig
    runtime_report: dict[str, object]
    tuning_mode: str
    hw_threads: int
    profile_path: Path | None

    def __post_init__(self) -> None:
        if not isinstance(self.opts, SolverOptions):
            self.opts = _solver_options_from_raw(self.opts)


@dataclass(frozen=True, slots=True)
class _PatternAutotuneSubset:
    x_data: Matrix
    mask: MaskMatrix
    obs_patterns: list[list[int]]
    pattern_index: IndexArray
    columns: IndexArray


# ---------------------------------------------------------------------------
# Orchestration helpers
# ---------------------------------------------------------------------------


def _validate_dense_mask_budget(
    x: InputMatrix, mask_override: InputMask | None, opts: MutableMapping[str, object]
) -> None:
    """Guard against densifying masks beyond the configured budget.

    Raises:
        ValueError: If the dense mask would exceed ``max_dense_bytes``.
    """
    if not sp.issparse(x) or mask_override is None or sp.issparse(mask_override):
        return

    max_dense_bytes = resolve_max_dense_bytes(opts.get("max_dense_bytes"))
    over, est_bytes = exceeds_budget(np.shape(mask_override), np.bool_, max_dense_bytes)
    preflight_obj = opts.setdefault("_runtime_preflight", [])
    preflight = cast("list[dict[str, object]]", preflight_obj)
    preflight.append({
        "check": "dense_mask_budget",
        "is_sparse_input": True,
        "mask_sparse": False,
        "estimate_bytes": int(est_bytes),
        "max_dense_bytes": max_dense_bytes,
        "over_budget": bool(over),
    })
    if not over:
        return

    budget = 0 if max_dense_bytes is None else max_dense_bytes
    msg = (
        "Dense mask would exceed max_dense_bytes: "
        f"{format_bytes(est_bytes)} > {format_bytes(int(budget))}"
    )
    raise ValueError(msg)


def _prepare_problem(
    x: InputMatrix,
    opts: MutableMapping[str, object],
    *,
    mask_override: InputMask | None = None,
) -> PreparedProblem:
    _validate_dense_mask_budget(x, mask_override, opts)
    x_data, x_probe, mask_prepared, n1x, n2x, row_idx, col_idx = _prepare_data(
        x, opts, mask_override=mask_override
    )
    x_data, x_probe, mask, mask_probe, n_obs_row, n_data, n_probe = (
        _build_masks_and_counts(
            x_data,
            x_probe,
            opts,
            mask_override=mask_prepared,
        )
    )
    ix_obs, jx_obs = _observed_indices_with_mode(
        x_data,
        mask,
        str(opts.get("compat_mode", "strict_legacy")),
    )

    pattern_info = _missing_patterns_info(mask, opts, n_samples=x_data.shape[1])

    return PreparedProblem(
        x_data=x_data,
        x_probe=x_probe,
        mask=mask,
        mask_probe=mask_probe,
        n_obs_row=n_obs_row,
        n_data=float(n_data),
        n_probe=int(n_probe),
        ix_obs=ix_obs,
        jx_obs=jx_obs,
        n_features=int(x_data.shape[0]),
        n_samples=int(x_data.shape[1]),
        n1x=int(n1x),
        n2x=int(n2x),
        row_idx=row_idx,
        col_idx=col_idx,
        n_patterns=int(pattern_info[0]),
        obs_patterns=pattern_info[1],
        pattern_index=pattern_info[2],
    )


def _auto_masked_batch_size(
    prepared: PreparedProblem, opts: MutableMapping[str, object]
) -> int:
    """Choose a masked_batch_size when user did not override it.

    Heuristic: enable batching only when pattern count is moderately large to
    reduce Python overhead while keeping per-batch work sizable.

    Returns:
        Auto-chosen batch size; ``0`` leaves batching disabled.
    """
    user_val = _int_opt(opts.get("masked_batch_size", 0))
    if user_val > 0:
        return user_val

    n_patterns = prepared.n_patterns
    if n_patterns <= 64:
        return 0

    # Use pattern count as the primary signal; cap to keep batches balanced.
    if n_patterns >= 512:
        return 512
    if n_patterns >= 256:
        return 256
    if prepared.n_data > 200_000 or n_patterns >= 128:
        return min(192, n_patterns)
    return 0


def _adjust_opts_for_explicit_init(opts: MutableMapping[str, object]) -> None:
    """Align hyperparameters when an explicit init is provided.

    Avoids drifting away from supplied MATLAB-style initializations by
    extending ``niter_broadprior`` and optionally capping ``maxiters`` when
    a learning curve is present in ``init``.
    """
    init_val = opts.get("init")
    if init_val is None or (isinstance(init_val, str) and init_val.lower() == "random"):
        return
    if isinstance(init_val, StartingValues):
        # The fit must be the same as the one that draws these values itself.
        return

    maxiters = _int_opt(opts.get("maxiters", 0))
    nbp = _int_opt(opts.get("niter_broadprior", 0))
    if nbp <= maxiters:
        opts["niter_broadprior"] = maxiters + 1

    lc = getattr(init_val, "lc", None)
    lc_rms = getattr(lc, "rms", None) if lc is not None else None
    if lc_rms is None:
        return

    try:
        opts["maxiters"] = 0
    except (TypeError, ValueError):
        logger.debug("init.lc.rms length not usable; leaving maxiters unchanged.")


def _initialize_model(
    *,
    prepared: PreparedProblem,
    n_components: int,
    use_prior: bool,
    use_postvar: bool,
    opts: MutableMapping[str, object],
) -> TrainingState:
    shapes = InitShapes(
        n_features=prepared.n_features,
        n_samples=prepared.n_samples,
        n_components=n_components,
        n_obs_patterns=prepared.n_patterns,
    )

    init_ctx = InitContext(
        x_data=prepared.x_data,
        x_probe=prepared.x_probe,
        mask=prepared.mask,
        mask_probe=prepared.mask_probe,
        shapes=shapes,
        pattern_index=prepared.pattern_index,
        n_obs_row=prepared.n_obs_row,
        use_prior=use_prior,
        use_postvar=use_postvar,
        opts=opts,
    )

    init_params = _initialize_parameters(init_ctx)

    # Ensure the prepared data seen by the training loop is already centered by
    # the initial Mu. This mirrors the MATLAB flow where SubtractMu is called
    # once before the first iteration. PreparedProblem is mutable, so keep the
    # centered views here to avoid double-centering on the first bias update.
    prepared.x_data = init_params[9]
    prepared.x_probe = init_params[10]

    # Initial monitoring returns: (rms, err_mx, prms, lc, dsph).
    _, err_mx, _, lc, dsph = _initial_monitoring(
        InitialMonitoringInputs(
            x_data=init_params[9],
            x_probe=init_params[10],
            mask=prepared.mask,
            mask_probe=prepared.mask_probe,
            n_data=float(prepared.n_data),
            n_probe=int(prepared.n_probe),
            a=init_params[0],
            s=init_params[1],
            opts=opts,
        )
    )

    model = ModelState(
        a=init_params[0],
        s=init_params[1],
        mu=init_params[2],
        noise_var=float(init_params[3]),
        av=init_params[4],
        sv=init_params[5],
        muv=init_params[6],
        va=init_params[7],
        vmu=float(init_params[8]),
    )
    return TrainingState(
        model=model,
        lc=lc,
        dsph=dsph,
        err_mx=err_mx,
        a_old=init_params[0].copy(),
        time_start=time.time(),
        runtime_report=None,
    )


_DENSE_COMPLEMENT_MIN_CELLS = 100_000


def _dense_complement_thresholds(n_components: int) -> tuple[float, float]:
    """Return conservative score and loading density crossovers.

    The safety margin above the direct-kernel crossover keeps ``auto`` on the
    observed-cell path unless both complement kernels have a clear advantage.
    """
    components = max(1, int(n_components))
    threshold = min(0.99, max(0.75, 1.02 - 0.01 * components))
    return threshold, threshold


def _resolve_dense_sufficient_statistics(
    *,
    prepared: PreparedProblem,
    workload: RuntimeWorkloadProfile,
    opts: MutableMapping[str, object],
    runtime_report: dict[str, object],
) -> None:
    """Resolve observed-cell versus complete-minus-missing accumulation."""
    mode = str(opts.get("dense_sufficient_statistics", "auto")).strip().lower()
    total_cells = max(1, workload.n_features * workload.n_samples)
    observed_fraction = float(workload.n_observed) / float(total_cells)
    score_threshold, loading_threshold = _dense_complement_thresholds(
        workload.n_components
    )
    dense_no_patterns = not workload.is_sparse and prepared.pattern_index is None

    if mode == "complement":
        score_use_complement = dense_no_patterns
        loading_use_complement = dense_no_patterns
        source = "user"
    elif mode == "observed":
        score_use_complement = False
        loading_use_complement = False
        source = "user"
    else:
        eligible = dense_no_patterns and total_cells >= _DENSE_COMPLEMENT_MIN_CELLS
        score_use_complement = eligible and observed_fraction >= score_threshold
        loading_use_complement = eligible and observed_fraction >= loading_threshold
        source = "density_heuristic"

    opts["_dense_score_use_complement"] = score_use_complement
    opts["_dense_loading_use_complement"] = loading_use_complement
    runtime_report["dense_sufficient_statistics"] = {
        "requested": mode,
        "score_mode": "complement" if score_use_complement else "observed",
        "loading_mode": ("complement" if loading_use_complement else "observed"),
        "observed_fraction": observed_fraction,
        "score_density_threshold": score_threshold,
        "loading_density_threshold": loading_threshold,
        "minimum_cells": _DENSE_COMPLEMENT_MIN_CELLS,
        "eligible": dense_no_patterns,
        "source": source,
    }


def _resolve_noise_sufficient_statistics(
    *,
    prepared: PreparedProblem,
    workload: RuntimeWorkloadProfile,
    opts: MutableMapping[str, object],
    runtime_report: dict[str, object],
) -> None:
    mode = str(opts.get("noise_sufficient_statistics", "auto"))
    total = prepared.n_features * prepared.n_samples
    eligible = mode == "complement" or (
        mode == "auto"
        and not workload.is_sparse
        and total >= 4096
        and workload.n_components >= 8
    )
    eligible = eligible and prepared.n_data == prepared.ix_obs.size
    plan = (
        prepare_noise_complement(
            (prepared.n_features, prepared.n_samples),
            prepared.ix_obs,
            prepared.jx_obs,
        )
        if eligible
        else None
    )
    opts["_noise_complement"] = plan
    runtime_report["noise_sufficient_statistics"] = {
        "requested": mode,
        "planned": "complement" if plan is not None else "observed_or_complete",
        "missing_coordinates": int(plan.rows.size) if plan is not None else 0,
        "coordinate_bytes": int(plan.rows.nbytes + plan.columns.nbytes)
        if plan is not None
        else 0,
        "observation_count_matches": prepared.n_data == prepared.ix_obs.size,
        "preparation_grid_bytes": int(total) if plan is not None else 0,
        "packing_upper_bound_bytes_per_iteration": 8
        * workload.n_components**2
        * (prepared.n_features + prepared.n_samples),
        "complete_iterations": 0,
        "complement_iterations": 0,
        "observed_iterations": 0,
        "screen": (
            "conservative roundoff heuristic; observed fallback, not a certified bound"
        ),
    }


def _probe_covariances(store: CovarianceStore) -> Float64Array | None:
    return _covariances_stack(store) if len(store) else None


def _runtime_execution_signature(
    prepared: PreparedProblem, training: TrainingState, opts: Mapping[str, object]
) -> tuple[tuple[str, str], ...]:
    model = training.model
    return tuple(
        sorted(
            {
                "loading_covariances": str(bool(len(model.av))),
                "score_covariances": str(bool(len(model.sv))),
                "loading_layout": str(model.a.strides),
                "score_layout": str(model.s.strides),
                "x_layout": str(getattr(prepared.x_data, "strides", "sparse")),
                "patterns": str(prepared.pattern_index is not None),
                "score_complement": str(opts.get("_dense_score_use_complement", False)),
                "loading_complement": str(
                    opts.get("_dense_loading_use_complement", False)
                ),
                "noise_statistics": str(
                    opts.get("noise_sufficient_statistics", "auto")
                ),
            }.items()
        )
    )


def _probe_within_resource_budget(ctx: _AutotuneContext) -> bool:
    rank = ctx.workload.n_components
    estimated = 8 * rank * rank * (ctx.workload.n_features + ctx.workload.n_samples)
    work = ctx.workload.n_observed * max(1, rank * rank)
    if rank <= 128 and estimated <= 64 * 1024**2 and work <= 200_000_000:
        return True
    ctx.runtime_report["autotune_probe"] = {
        "status": "skipped",
        "reason": "covariance_probe_resource_limit",
        "covariance_bytes_upper_bound": estimated,
        "maximum_rank": 128,
        "maximum_covariance_bytes": 64 * 1024**2,
        "observed_rank_squared_work": work,
        "maximum_observed_rank_squared_work": 200_000_000,
    }
    return False


def _resolve_runtime_threads_for_training(
    *,
    prepared: PreparedProblem,
    training: TrainingState,
    opts: MutableMapping[str, object],
) -> tuple[RuntimeThreadConfig, dict[str, object]]:
    workload = RuntimeWorkloadProfile(
        n_features=int(prepared.n_features),
        n_samples=int(prepared.n_samples),
        n_components=int(training.model.s.shape[0]),
        n_observed=max(0, int(prepared.n_data)),
        is_sparse=bool(sp.issparse(prepared.x_data)),
    )

    execution_report: dict[str, object] = {}
    _resolve_dense_sufficient_statistics(
        prepared=prepared,
        workload=workload,
        opts=opts,
        runtime_report=execution_report,
    )
    _resolve_noise_sufficient_statistics(
        prepared=prepared, workload=workload, opts=opts, runtime_report=execution_report
    )
    workload = replace(
        workload, execution=_runtime_execution_signature(prepared, training, opts)
    )
    _ensure_phase_timing_keys(training.lc)

    runtime_threads, runtime_report = resolve_runtime_thread_config_with_report(
        dict(opts),
        workload=workload,
    )
    runtime_report.update(execution_report)
    preflight = opts.pop("_runtime_preflight", None)
    if preflight:
        runtime_report["preflight"] = preflight

    tuning_mode = str(runtime_report.get("runtime_tuning", "off"))
    accessor_source_override: str | None = None
    cov_source_override: str | None = None
    if tuning_mode in {"safe", "aggressive"}:
        ctx = _AutotuneContext(
            prepared=prepared,
            training=training,
            opts=_typed_solver_options(opts),
            workload=workload,
            runtime_threads=runtime_threads,
            runtime_report=runtime_report,
            tuning_mode=tuning_mode,
            hw_threads=_available_cpu_count(),
            profile_path=resolve_profile_path(opts.get("runtime_profile")),
        )

        ctx.runtime_threads, ctx.runtime_report = _autotune_dense_masked_runtime(ctx)
        ctx.runtime_threads, ctx.runtime_report = _autotune_sparse_runtime(ctx)
        ctx.runtime_threads, ctx.runtime_report, accessor_source_override = (
            _autotune_masked_batch_and_accessor(ctx)
        )
        ctx.runtime_threads, ctx.runtime_report, cov_source_override = (
            _autotune_cov_writeback_mode(ctx)
        )

        runtime_threads, runtime_report = ctx.runtime_threads, ctx.runtime_report
        if ctx.opts is not opts:
            for key in ("masked_batch_size", "accessor_mode", "cov_writeback_mode"):
                opts[key] = ctx.opts[key]

    cov_writeback_mode, log_stride, accessor_mode, behavior_sources = (
        _resolve_runtime_behavior(
            opts=opts,
            tuning_mode=tuning_mode,
            cov_source_override=cov_source_override,
            accessor_source_override=accessor_source_override,
        )
    )
    runtime_report["cov_writeback_mode"] = cov_writeback_mode
    runtime_report["angle_rule"] = str(opts["angle_rule"])
    runtime_report["bias_update_order"] = str(opts["bias_update_order"])
    runtime_report["variance_update_order"] = str(opts["variance_update_order"])
    runtime_report["log_progress_stride"] = int(log_stride)
    runtime_report["accessor_mode"] = accessor_mode
    runtime_report["behavior_sources"] = behavior_sources
    if bool(opts.get("runtime_report", False)):
        runtime_report["execution_pools"] = execution_pools(
            runtime_threads,
            workload,
            patterns=prepared.pattern_index is not None,
            loading_covariances=bool(len(training.model.av)),
            score_covariances=bool(len(training.model.sv)),
            bias=bool(opts.get("bias", True)),
            missing_count=(
                cast("NoiseComplement", opts["_noise_complement"]).rows.size
                if opts.get("_noise_complement") is not None
                else None
            ),
        )
    return runtime_threads, runtime_report


def _autotune_dense_masked_runtime(
    ctx: _AutotuneContext,
) -> tuple[RuntimeThreadConfig, dict[str, object]]:
    if (
        ctx.workload.is_sparse
        or ctx.prepared.mask is None
        or ctx.prepared.pattern_index is not None
        or not _probe_within_resource_budget(ctx)
    ):
        return ctx.runtime_threads, ctx.runtime_report

    cap = _thread_cap(
        hint_threads=ctx.runtime_threads.score_update_dense
        or ctx.runtime_threads.loadings_update_dense,
        global_hint=ctx.opts.config.num_cpu,
        hw_threads=ctx.hw_threads,
    )

    candidates = _dense_autotune_candidates(ctx, cap)
    if not candidates:
        return ctx.runtime_threads, ctx.runtime_report

    reps = 1 if ctx.tuning_mode == "safe" else 2
    max_time = 0.25 if ctx.tuning_mode == "safe" else 0.6
    packing_start = time.perf_counter()
    inputs = _build_dense_cov_inputs(ctx)
    packing_seconds = time.perf_counter() - packing_start

    try:
        best_score, best_load, auto_report = autotune_dense_masked_threads(
            inputs,
            candidates=candidates,
            reps=reps,
            max_total_time=max_time,
            tuning_mode=ctx.tuning_mode,
        )
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        ctx.runtime_report["autotune_dense_masked"] = {
            "mode": ctx.tuning_mode,
            "status": "fallback",
            "reason": "benchmark_numerical_failure",
            "exception_type": type(exc).__name__,
        }
        return ctx.runtime_threads, ctx.runtime_report

    auto_report["input_pack_seconds"] = packing_seconds
    auto_report["elapsed_sec"] = (
        float(cast("float", auto_report.get("elapsed_sec", 0.0))) + packing_seconds
    )
    if not auto_report.get("score") or not auto_report.get("loadings"):
        auto_report["status"] = "insufficient_probe_budget"
        ctx.runtime_report["autotune_probe"] = auto_report
        return ctx.runtime_threads, ctx.runtime_report

    runtime_threads = replace(
        ctx.runtime_threads,
        score_update_dense=int(best_score),
        loadings_update_dense=int(best_load),
    )
    runtime_report: dict[str, object] = ctx.runtime_report
    kernel_values = cast(
        "dict[str, object]",
        runtime_report.setdefault("kernel_values", {}),
    )
    kernel_sources = cast(
        "dict[str, object]",
        runtime_report.setdefault("kernel_sources", {}),
    )
    kernel_values["score_update_dense"] = int(best_score)
    kernel_values["loadings_update_dense"] = int(best_load)
    kernel_sources["score_update_dense"] = "autotune_measure"
    kernel_sources["loadings_update_dense"] = "autotune_measure"
    runtime_report["autotune_dense_masked"] = auto_report

    with contextlib.suppress(OSError):
        saved = save_autotune_profile_rule(
            profile_path=ctx.profile_path,
            workload=ctx.workload,
            score_threads=int(best_score),
            loadings_threads=int(best_load),
            source=f"autotune_dense_masked_{ctx.tuning_mode}",
        )
        if saved and ctx.profile_path is not None:
            runtime_report["runtime_profile_saved"] = str(ctx.profile_path)

    return runtime_threads, runtime_report


def _build_pattern_autotune_subset(
    ctx: _AutotuneContext, *, max_columns: int
) -> _PatternAutotuneSubset | None:
    obs_patterns = ctx.prepared.obs_patterns
    if not obs_patterns:
        return None

    budget = max(1, int(max_columns))
    per_pattern_cap = 4 if ctx.tuning_mode == "aggressive" else 2
    selected_cols: list[int] = []
    pattern_index: list[int] = []
    compact_patterns: list[list[int]] = []

    for cols in obs_patterns:
        if not cols or len(selected_cols) >= budget:
            continue

        take = min(len(cols), per_pattern_cap, budget - len(selected_cols))
        if take <= 0:
            continue

        pattern_id = len(compact_patterns)
        compact_patterns.append([])
        for col in cols[:take]:
            if len(selected_cols) >= budget:
                break
            new_idx = len(selected_cols)
            selected_cols.append(int(col))
            pattern_index.append(pattern_id)
            compact_patterns[pattern_id].append(new_idx)

        if len(selected_cols) >= budget:
            break

    if not selected_cols:
        return None

    col_idx = np.asarray(selected_cols, dtype=int)
    return _PatternAutotuneSubset(
        x_data=ctx.prepared.x_data[:, col_idx],
        mask=ctx.prepared.mask[:, col_idx],
        obs_patterns=compact_patterns,
        pattern_index=np.asarray(pattern_index, dtype=int),
        columns=col_idx,
    )


def _pattern_batch_candidates(
    subset: _PatternAutotuneSubset, tuning_mode: str
) -> list[int]:
    cap = int(subset.pattern_index.shape[0])
    max_per_pattern = max((len(cols) for cols in subset.obs_patterns), default=0)
    cap = max(cap, max_per_pattern)

    candidates = [0]
    if cap >= 8:
        candidates.append(min(cap, 16))
    if cap >= 24:
        candidates.append(min(cap, 32))
    if tuning_mode == "aggressive" and cap >= 48:
        candidates.append(min(cap, 64))

    return sorted({max(0, int(val)) for val in candidates})


def _measure_pattern_autotune_combo(
    ctx: _AutotuneContext,
    subset: _PatternAutotuneSubset,
    *,
    pattern_batch_size: int,
    accessor_mode: str,
    reps: int,
) -> float:
    def _make_state() -> ScoreState:
        scores = np.asarray(
            ctx.training.model.s[:, subset.columns], dtype=np.float64, order="C"
        ).copy()

        n_patterns = len(subset.obs_patterns)
        components = scores.shape[0]
        score_covariances = ctx.training.model.sv
        if isinstance(score_covariances, np.ndarray):
            if score_covariances.shape[0] >= n_patterns:
                sv_local: CovarianceStore = np.asarray(
                    score_covariances[:n_patterns, :, :],
                    dtype=np.float64,
                    order="C",
                ).copy()
            else:
                sv_local = np.zeros(
                    (n_patterns, components, components), dtype=np.float64
                )
        elif len(score_covariances) >= n_patterns:
            sv_local = [
                np.asarray(score_covariances[idx], dtype=np.float64, order="C").copy()
                for idx in range(n_patterns)
            ]
        else:
            eye = np.eye(components, dtype=np.float64)
            sv_local = [eye.copy() for _ in range(n_patterns)]

        x_csr, x_csc = _coerce_sparse_views(subset.x_data)

        return ScoreState(
            x_data=subset.x_data,
            mask=subset.mask,
            loadings=np.asarray(ctx.training.model.a, dtype=np.float64, order="C"),
            scores=scores,
            loading_covariances=ctx.training.model.av,
            score_covariances=sv_local,
            pattern_index=np.asarray(subset.pattern_index, dtype=int),
            obs_patterns=[list(cols) for cols in subset.obs_patterns],
            noise_var=float(ctx.training.model.noise_var),
            eye_components=np.eye(ctx.training.model.s.shape[0]),
            verbose=0,
            pattern_batch_size=int(pattern_batch_size),
            sparse_num_cpu=ctx.runtime_threads.score_update_sparse,
            dense_num_cpu=ctx.runtime_threads.score_update_dense,
            x_csr=x_csr,
            x_csc=x_csc,
            cov_writeback_mode=str(ctx.opts.config.cov_writeback_mode),
            log_progress_stride=0,
            accessor_mode=str(accessor_mode),
        )

    start = time.perf_counter()
    for _ in range(reps):
        _update_scores(_make_state())
    return (time.perf_counter() - start) / float(max(1, reps))


def _benchmark_pattern_combos(
    ctx: _AutotuneContext,
    subset: _PatternAutotuneSubset,
    combos: list[tuple[int, str]],
    *,
    reps: int,
    max_total_time: float,
) -> tuple[tuple[int, str], dict[str, float], float]:
    start = time.perf_counter()
    best_combo = combos[0]
    best_time = float("inf")
    timings: dict[str, float] = {}

    for batch, accessor in combos:
        if timings and (time.perf_counter() - start) > max_total_time:
            break

        elapsed = _measure_pattern_autotune_combo(
            ctx,
            subset,
            pattern_batch_size=batch,
            accessor_mode=accessor,
            reps=reps,
        )
        timings[f"{batch}:{accessor}"] = float(elapsed)

        if elapsed < best_time:
            best_time = elapsed
            best_combo = (batch, accessor)

    return best_combo, timings, float(time.perf_counter() - start)


def _autotune_masked_batch_and_accessor(
    ctx: _AutotuneContext,
) -> tuple[RuntimeThreadConfig, dict[str, object], str | None]:
    accessor_source_override: str | None = None

    if ctx.prepared.pattern_index is None or not ctx.prepared.obs_patterns:
        return ctx.runtime_threads, ctx.runtime_report, accessor_source_override

    if not _probe_within_resource_budget(ctx):
        return ctx.runtime_threads, ctx.runtime_report, accessor_source_override

    subset = _build_pattern_autotune_subset(
        ctx, max_columns=96 if ctx.tuning_mode == "aggressive" else 64
    )
    if subset is None:
        return ctx.runtime_threads, ctx.runtime_report, accessor_source_override

    user_batch = _int_opt(ctx.opts.config.masked_batch_size)
    batch_candidates = (
        [user_batch]
        if user_batch > 0
        else _pattern_batch_candidates(subset, ctx.tuning_mode)
    )

    accessor_raw = ctx.opts.config.accessor_mode
    accessor_normalized = normalize_accessor_mode(accessor_raw)
    if accessor_raw is not None and accessor_normalized != "auto":
        accessor_candidates = [accessor_normalized]
    else:
        accessor_candidates = ["legacy", "buffered"]

    combos = [
        (batch, accessor)
        for batch in batch_candidates
        for accessor in accessor_candidates
        if not (accessor == "buffered" and batch > 1)
    ]

    if not combos:
        return ctx.runtime_threads, ctx.runtime_report, accessor_source_override

    reps = 1 if ctx.tuning_mode == "safe" else 2
    best_combo, timings, elapsed_total = _benchmark_pattern_combos(
        ctx,
        subset,
        combos,
        reps=reps,
        max_total_time=0.35 if ctx.tuning_mode == "safe" else 0.8,
    )

    best_batch, best_accessor = best_combo
    ctx.opts["masked_batch_size"] = int(best_batch)
    ctx.opts["accessor_mode"] = str(best_accessor)
    accessor_source_override = "autotune_measure"

    runtime_report = ctx.runtime_report
    runtime_report["autotune_masked_batch"] = {
        "best": {
            "masked_batch_size": int(best_batch),
            "accessor_mode": str(best_accessor),
        },
        "candidates": [
            {"masked_batch_size": int(batch), "accessor_mode": str(accessor)}
            for batch, accessor in combos
        ],
        "timings": timings,
        "elapsed_sec": float(elapsed_total),
        "reps": int(reps),
        "subset_columns": int(subset.pattern_index.shape[0]),
        "tuning_mode": ctx.tuning_mode,
    }

    return ctx.runtime_threads, runtime_report, accessor_source_override


def _autotune_sparse_runtime(
    ctx: _AutotuneContext,
) -> tuple[RuntimeThreadConfig, dict[str, object]]:
    if (
        not ctx.workload.is_sparse
        or ctx.prepared.pattern_index is not None
        or not _probe_within_resource_budget(ctx)
    ):
        return ctx.runtime_threads, ctx.runtime_report

    cap = _thread_cap(
        hint_threads=ctx.runtime_threads.score_update_sparse
        or ctx.runtime_threads.loadings_update_sparse,
        global_hint=ctx.opts.config.num_cpu,
        hw_threads=ctx.hw_threads,
    )
    candidates = _dense_autotune_candidates(ctx, cap)
    if not candidates:
        return ctx.runtime_threads, ctx.runtime_report

    reps = 1 if ctx.tuning_mode == "safe" else 2
    max_time = 0.35 if ctx.tuning_mode == "safe" else 0.8
    packing_start = time.perf_counter()
    inputs = _build_sparse_cov_inputs(ctx)
    packing_seconds = time.perf_counter() - packing_start

    best_score, best_load, auto_report = autotune_sparse_nopattern_threads(
        inputs,
        candidates=candidates,
        reps=reps,
        max_total_time=max_time,
        tuning_mode=ctx.tuning_mode,
    )

    auto_report["input_pack_seconds"] = packing_seconds
    auto_report["elapsed_sec"] = (
        float(cast("float", auto_report.get("elapsed_sec", 0.0))) + packing_seconds
    )
    if not auto_report.get("score") or not auto_report.get("loadings"):
        auto_report["status"] = "insufficient_probe_budget"
        ctx.runtime_report["autotune_probe"] = auto_report
        return ctx.runtime_threads, ctx.runtime_report

    runtime_threads = replace(
        ctx.runtime_threads,
        score_update_sparse=int(best_score),
        loadings_update_sparse=int(best_load),
    )
    runtime_report: dict[str, object] = ctx.runtime_report
    kernel_values = cast(
        "dict[str, object]",
        runtime_report.setdefault("kernel_values", {}),
    )
    kernel_sources = cast(
        "dict[str, object]",
        runtime_report.setdefault("kernel_sources", {}),
    )
    kernel_values["score_update_sparse"] = int(best_score)
    kernel_values["loadings_update_sparse"] = int(best_load)
    kernel_sources["score_update_sparse"] = "autotune_measure"
    kernel_sources["loadings_update_sparse"] = "autotune_measure"
    runtime_report["autotune_sparse"] = auto_report

    with contextlib.suppress(OSError):
        saved = save_autotune_profile_rule(
            profile_path=ctx.profile_path,
            workload=ctx.workload,
            score_threads=int(best_score),
            loadings_threads=int(best_load),
        )
        if saved and ctx.profile_path is not None:
            runtime_report["runtime_profile_saved"] = str(ctx.profile_path)

    return runtime_threads, runtime_report


def _build_sparse_cov_inputs(ctx: _AutotuneContext) -> SparseAutotuneInputs:
    x_csc = sp.csc_array(ctx.prepared.x_data)
    x_csr = sp.csr_array(ctx.prepared.x_data)
    prior_prec = _prior_precision_matrix(
        ctx.training.model.va, ctx.training.model.noise_var
    )
    return SparseAutotuneInputs(
        n_features=ctx.prepared.n_features,
        n_samples=ctx.prepared.n_samples,
        x_csc_data=np.asarray(x_csc.data, dtype=np.float64),
        x_csc_indices=np.asarray(x_csc.indices, dtype=np.int32),
        x_csc_indptr=np.asarray(x_csc.indptr, dtype=np.int32),
        x_csr_data=np.asarray(x_csr.data, dtype=np.float64),
        x_csr_indices=np.asarray(x_csr.indices, dtype=np.int32),
        x_csr_indptr=np.asarray(x_csr.indptr, dtype=np.int32),
        loadings=np.asarray(ctx.training.model.a, dtype=np.float64),
        scores=np.asarray(ctx.training.model.s, dtype=np.float64),
        noise_var=float(ctx.training.model.noise_var),
        prior_prec=np.asarray(prior_prec, dtype=np.float64),
        loading_covariances=_probe_covariances(ctx.training.model.av),
        score_covariances=_probe_covariances(ctx.training.model.sv),
        return_score_covariances=bool(len(ctx.training.model.sv)),
        return_loading_covariances=bool(len(ctx.training.model.av)),
    )


def _build_dense_cov_inputs(ctx: _AutotuneContext) -> DenseMaskedAutotuneInputs:
    prior_prec = _prior_precision_matrix(
        ctx.training.model.va, ctx.training.model.noise_var
    )
    return DenseMaskedAutotuneInputs(
        score_use_complement=bool(ctx.opts.dense_score_use_complement),
        loading_use_complement=bool(ctx.opts.dense_loading_use_complement),
        x_data=np.asarray(ctx.prepared.x_data, dtype=np.float64),
        mask=np.asarray(ctx.prepared.mask, dtype=np.bool_),
        loadings=np.asarray(ctx.training.model.a, dtype=np.float64),
        scores=np.asarray(ctx.training.model.s, dtype=np.float64),
        noise_var=float(ctx.training.model.noise_var),
        prior_prec=np.asarray(prior_prec, dtype=np.float64),
        loading_covariances=_probe_covariances(ctx.training.model.av),
        score_covariances=_probe_covariances(ctx.training.model.sv),
        return_score_covariances=bool(len(ctx.training.model.sv)),
        return_loading_covariances=bool(len(ctx.training.model.av)),
    )


def _autotune_cov_writeback_mode(
    ctx: _AutotuneContext,
) -> tuple[RuntimeThreadConfig, dict[str, object], str | None]:
    cov_raw = ctx.opts.config.cov_writeback_mode
    cov_mode_normalized = normalize_cov_writeback_mode(cov_raw)

    if cov_raw is not None and cov_mode_normalized != "auto":
        return ctx.runtime_threads, ctx.runtime_report, None

    if (
        ctx.prepared.mask is None
        or ctx.prepared.pattern_index is not None
        or not _probe_within_resource_budget(ctx)
    ):
        return ctx.runtime_threads, ctx.runtime_report, None

    reps = 1 if ctx.tuning_mode == "safe" else 2
    max_time = 0.25 if ctx.tuning_mode == "safe" else 0.6

    modes = ("python", "bulk", "kernel")
    if ctx.workload.is_sparse:
        inputs_sparse = _build_sparse_cov_inputs(ctx)

        mode, timings, elapsed = autotune_cov_writeback_mode_sparse(
            inputs_sparse,
            modes=modes,
            reps=reps,
            max_total_time=max_time,
            num_cpu_score=max(1, int(ctx.runtime_threads.score_update_sparse)),
            num_cpu_load=max(1, int(ctx.runtime_threads.loadings_update_sparse)),
        )
        workload = "sparse"
    else:
        inputs_dense = _build_dense_cov_inputs(ctx)

        mode, timings, elapsed = autotune_cov_writeback_mode_dense(
            inputs_dense,
            modes=modes,
            reps=reps,
            max_total_time=max_time,
            num_cpu_score=max(1, int(ctx.runtime_threads.score_update_dense)),
            num_cpu_load=max(1, int(ctx.runtime_threads.loadings_update_dense)),
        )
        workload = "dense"

    ctx.opts["cov_writeback_mode"] = mode
    runtime_report = ctx.runtime_report
    runtime_report["cov_writeback_autotune"] = {
        "mode": mode,
        "timings": timings,
        "elapsed_sec": float(elapsed),
        "modes": list(modes),
        "tuning_mode": ctx.tuning_mode,
        "workload": workload,
    }

    kernel_values = cast(
        "dict[str, object]",
        runtime_report.setdefault("kernel_values", {}),
    )
    kernel_sources = cast(
        "dict[str, object]",
        runtime_report.setdefault("kernel_sources", {}),
    )
    kernel_values["cov_writeback_mode"] = mode
    kernel_sources["cov_writeback_mode"] = "autotune_measure"

    return ctx.runtime_threads, runtime_report, "autotune_measure"


def _dense_autotune_candidates(ctx: _AutotuneContext, cap: int) -> list[int]:
    score_candidates = _build_dense_autotune_candidates(
        max_threads=cap,
        axis_limit=ctx.prepared.n_samples,
        tuning_mode=ctx.tuning_mode,
    )
    load_candidates = _build_dense_autotune_candidates(
        max_threads=cap,
        axis_limit=ctx.prepared.n_features,
        tuning_mode=ctx.tuning_mode,
    )
    return sorted(set(score_candidates + load_candidates))


def _resolve_runtime_behavior(
    *,
    opts: MutableMapping[str, object],
    tuning_mode: str,
    cov_source_override: str | None = None,
    accessor_source_override: str | None = None,
) -> tuple[str, int, str, dict[str, str]]:
    cov_raw = opts.get("cov_writeback_mode")
    cov_mode = normalize_cov_writeback_mode(cov_raw)
    cov_source = cov_source_override or ("option" if cov_raw is not None else "default")

    if cov_mode == "auto":
        if tuning_mode in {"safe", "aggressive"}:
            cov_mode = "bulk"
            cov_source = "tuning"
        else:
            cov_mode = "python"

    log_raw = opts.get("log_progress_stride")
    log_stride = normalize_log_progress_stride(log_raw, default=1)
    log_source = "option" if log_raw is not None else "default"

    verbose = _int_opt(opts.get("verbose", 0), default=0)
    if log_raw is None and tuning_mode in {"safe", "aggressive"} and verbose <= 0:
        log_stride = 0
        log_source = "tuning"

    opts["cov_writeback_mode"] = cov_mode
    opts["log_progress_stride"] = log_stride

    accessor_raw = opts.get("accessor_mode")
    accessor_mode = normalize_accessor_mode(accessor_raw)
    accessor_source = accessor_source_override or (
        "option" if accessor_raw is not None else "default"
    )

    if accessor_mode == "auto":
        if tuning_mode in {"safe", "aggressive"}:
            accessor_mode = "buffered"
            accessor_source = "tuning"
        else:
            accessor_mode = "legacy"
    opts["accessor_mode"] = accessor_mode

    return (
        cov_mode,
        int(log_stride),
        accessor_mode,
        {
            "cov_writeback_mode": cov_source,
            "log_progress_stride": log_source,
            "accessor_mode": accessor_source,
        },
    )


def _thread_cap(*, hint_threads: object, global_hint: object, hw_threads: int) -> int:
    cap = hw_threads
    if isinstance(hint_threads, int) and hint_threads > 0:
        return min(cap, int(hint_threads))
    if isinstance(global_hint, int) and global_hint > 0:
        return min(cap, int(global_hint))
    return cap


def _run_training_loop(
    *,
    prepared: PreparedProblem,
    training: TrainingState,
    use_prior: bool,
    opts: MutableMapping[str, object],
) -> TrainingState:
    """Run the VB / EM iterations, mutating and returning the training state.

    Returns:
        The updated ``TrainingState`` after running iterations or hitting a stop.
    """
    auto_batch = _auto_masked_batch_size(prepared, opts)
    if auto_batch > 0:
        opts["masked_batch_size"] = auto_batch
    runtime_threads, runtime_report = _resolve_runtime_threads_for_training(
        prepared=prepared,
        training=training,
        opts=opts,
    )
    training.runtime_report = runtime_report
    runtime_report["cost_diagnostics"] = {
        "mode": str(opts.get("cost_diagnostics", "trace")),
        "trace_required": _cost_trace_required(opts),
        "endpoint_evaluations": 0,
    }

    # Hyperparameters for Va, Vmu, V (kept here for compatibility).
    cfg = IterationConfig(
        hp_va=_float_opt(opts.get("hp_va", 0.001), default=0.001),
        hp_vb=_float_opt(opts.get("hp_vb", 0.001), default=0.001),
        hp_v=_float_opt(opts.get("hp_v", 0.001), default=0.001),
        eye_components=np.eye(training.model.s.shape[0], dtype=float),
        use_prior=use_prior,
        rotate_each_iter=bool(opts.get("rotate2pca", 0)),
        verbose=_int_opt(opts.get("verbose", 0)),
        num_cpu=max(0, _int_opt(opts.get("num_cpu", 1), default=1)),
        runtime_threads=runtime_threads,
        opts=_typed_solver_options(opts),
    )

    bias_state = BiasState(
        mu=training.model.mu,
        muv=training.model.muv,
        noise_var=float(training.model.noise_var),
        vmu=float(training.model.vmu),
        n_obs_row=prepared.n_obs_row,
    )
    centering_state = CenteringState(
        x_data=prepared.x_data,
        x_probe=prepared.x_probe,
        mask=prepared.mask,
        mask_probe=prepared.mask_probe,
    )

    maxiters_int = _int_opt(opts.get("maxiters", 0))
    probe_best = _initial_probe_best(training, opts)

    for iteration in range(1, maxiters_int + 1):
        ctx = IterationContext(
            iteration=iteration,
            prepared=prepared,
            training=training,
            bias_state=bias_state,
            centering_state=centering_state,
            cfg=cfg,
        )
        _iteration_step(ctx)
        bias_state = ctx.bias_state
        centering_state = ctx.centering_state

        _update_probe_best(probe_best, training, iteration)

        # Stopping condition is recorded by _iteration_step in lc/convmsg.
        if training.lc.get("_stop", [0.0])[-1]:
            break

    # Cleanup internal stop marker to keep lc stable for external callers.
    training.lc.pop("_stop", None)
    training.lc.pop("_criterion_patience", None)
    training.lc.pop("_previous_noise_variance", None)

    # Promote the accepted reason to a top-level learning-curve key. If no
    # eligible criterion stopped the loop, it exhausted maxiters.
    training.lc.pop("_candidate_convergence_reason", None)
    reason: str = str(training.lc.pop("_convergence_reason", "maxiters"))
    training.lc["convergence_reason"] = reason

    _finalize_probe_best(training, probe_best, reason)

    if (
        opts.get("cost_diagnostics") == "endpoint"
        and training.endpoint_s_xv is not None
    ):
        _record_endpoint_cost(ctx)

    return training


def _copy_model_state(model: ModelState) -> ModelState:
    """Return an independent snapshot suitable for probe-state restoration."""

    def copy_covariances(store: CovarianceStore) -> CovarianceStore:
        if isinstance(store, np.ndarray):
            return store.copy()
        return [np.asarray(value).copy() for value in store]

    return ModelState(
        a=model.a.copy(),
        s=model.s.copy(),
        mu=model.mu.copy(),
        noise_var=float(model.noise_var),
        av=copy_covariances(model.av),
        sv=copy_covariances(model.sv),
        muv=model.muv.copy(),
        va=model.va.copy(),
        vmu=float(model.vmu),
    )


def _initial_probe_best(
    training: TrainingState,
    opts: Mapping[str, object],
) -> _ProbeBestState:
    """Create probe tracking state from the initialization endpoint.

    Returns:
        Initialized best-probe metadata and optional model snapshot.
    """
    initial_rms = float(training.lc.get("prms", [float("nan")])[-1])
    restore = bool(opts.get("earlystop"))
    snapshot = (
        _copy_model_state(training.model)
        if restore and np.isfinite(initial_rms)
        else None
    )
    return _ProbeBestState(
        rms=initial_rms,
        iteration=0,
        model=snapshot,
        restore=restore,
    )


def _update_probe_best(
    best: _ProbeBestState,
    training: TrainingState,
    iteration: int,
) -> None:
    """Update probe metadata and, when enabled, the restorable snapshot."""
    current = float(training.lc.get("prms", [float("nan")])[-1])
    if not np.isfinite(current) or (np.isfinite(best.rms) and current >= best.rms):
        return
    best.rms = current
    best.iteration = iteration
    best.s_xv = training.endpoint_s_xv
    if best.restore:
        best.model = _copy_model_state(training.model)


def _finalize_probe_best(
    training: TrainingState,
    best: _ProbeBestState,
    reason: str,
) -> None:
    """Restore the best probe state when early stopping ended the fit."""
    terminal = max(0, len(training.lc.get("rms", [])) - 1)
    returned = terminal
    if reason == "earlystop" and best.model is not None:
        training.model = best.model
        training.endpoint_s_xv = best.s_xv
        returned = best.iteration

    training.lc["terminal_iteration"] = terminal
    training.lc["returned_iteration"] = returned
    if np.isfinite(best.rms):
        training.lc["best_probe_iteration"] = best.iteration
        training.lc["best_probe_rms"] = best.rms


def _ensure_phase_timing_keys(lc: LearningCurve) -> None:
    n_points = max(1, len(lc.get("rms", [])))
    for key in _PHASE_TIMING_KEYS:
        values = lc.get(key)
        if not values:
            lc[key] = [0.0] * n_points
            continue
        if len(values) < n_points:
            values.extend([0.0] * (n_points - len(values)))
        elif len(values) > n_points:
            del values[n_points:]


def _update_hyperpriors_phase(ctx: IterationContext) -> None:
    m = ctx.training.model
    cfg = ctx.cfg
    total = ctx.prepared.n_features * ctx.prepared.n_samples
    obs_frac = ctx.prepared.n_data / total if total > 0 else 1.0
    m.va, m.vmu = _update_hyperpriors(
        HyperpriorContext(
            iteration=ctx.iteration,
            use_prior=cfg.use_prior,
            niter_broadprior=_int_opt(cfg.opts.config.niter_broadprior),
            bias_enabled=bool(cfg.opts["bias"]),
            mu=ctx.bias_state.mu,
            mu_variances=ctx.bias_state.muv,
            loadings=m.a,
            loading_covariances=m.av,
            n_features=ctx.prepared.n_features,
            hp_va=cfg.hp_va,
            hp_vb=cfg.hp_vb,
            va=m.va,
            vmu=float(m.vmu),
            obs_fraction=obs_frac,
        )
    )
    if bool(cfg.opts.config.record_prior_trace):
        trace = ctx.training.lc.setdefault("prior_trace", [])
        trace.append(np.asarray(m.va, dtype=float).tolist())


def _refresh_prior_variances(
    *,
    prepared: PreparedProblem,
    training: TrainingState,
    use_prior: bool,
    opts: Mapping[str, object],
) -> None:
    """Re-estimate Va and Vmu from the returned loadings and bias.

    The last loadings update (and any final rotation) follows the last
    hyperprior update, so this makes the returned prior variances correspond
    to the returned components. Within the warm-up, Va keeps its broad value.
    """
    m = training.model
    total = prepared.n_features * prepared.n_samples
    m.va, m.vmu = _update_hyperpriors(
        HyperpriorContext(
            iteration=max(0, len(training.lc.get("rms", [])) - 1),
            use_prior=use_prior,
            niter_broadprior=_int_opt(opts.get("niter_broadprior", 0)),
            bias_enabled=bool(opts["bias"]),
            mu=m.mu,
            mu_variances=m.muv,
            loadings=m.a,
            loading_covariances=m.av,
            n_features=prepared.n_features,
            hp_va=_float_opt(opts.get("hp_va", 0.001), default=0.001),
            hp_vb=_float_opt(opts.get("hp_vb", 0.001), default=0.001),
            va=m.va,
            vmu=float(m.vmu),
            obs_fraction=prepared.n_data / total if total > 0 else 1.0,
        )
    )


def _bias_and_center(ctx: IterationContext) -> tuple[Matrix, Matrix | None]:
    training = ctx.training
    m = training.model
    cfg = ctx.cfg

    if bool(cfg.opts["bias"]):
        # Centering changes sparse values, even if an implementation reuses
        # the CSR object. Never retain a CSC value snapshot across that update.
        training.sparse_view_source = None
        training.sparse_csc = None

    ctx.bias_state.noise_var = float(m.noise_var)
    ctx.bias_state.vmu = float(m.vmu)

    ctx.bias_state, ctx.centering_state = _update_bias(
        bias_enabled=bool(cfg.opts["bias"]),
        bias_state=ctx.bias_state,
        err_mx=(
            training.err_mx
            if training.err_mx is not None
            else np.zeros((0, 0), dtype=float)
        ),
        centering=ctx.centering_state,
    )
    m.mu = ctx.bias_state.mu
    m.muv = ctx.bias_state.muv

    return ctx.centering_state.x_data, ctx.centering_state.x_probe


def _score_and_rotate(
    ctx: IterationContext, x_data: Matrix, x_probe: Matrix | None
) -> tuple[Matrix, Matrix | None, float]:
    m = ctx.training.model
    cfg = ctx.cfg
    score_start = time.perf_counter()
    score_x_csr, score_x_csc = _score_sparse_views(ctx.training, x_data)
    masked_batch_size = max(0, _int_opt(cfg.opts.config.masked_batch_size))

    score_state = ScoreState(
        x_data=x_data,
        mask=ctx.prepared.mask,
        loadings=m.a,
        scores=m.s,
        loading_covariances=m.av,
        score_covariances=m.sv,
        pattern_index=ctx.prepared.pattern_index,
        obs_patterns=ctx.prepared.obs_patterns,
        noise_var=float(m.noise_var),
        eye_components=cfg.eye_components,
        verbose=cfg.verbose,
        pattern_batch_size=masked_batch_size,
        x_csr=score_x_csr,
        x_csc=score_x_csc,
        sparse_num_cpu=cfg.runtime_threads.score_update_sparse,
        dense_num_cpu=cfg.runtime_threads.score_update_dense,
        dense_use_complement=bool(cfg.opts.dense_score_use_complement),
        cov_writeback_mode=str(cfg.opts.config.cov_writeback_mode),
        log_progress_stride=max(
            0, _int_opt(cfg.opts.config.log_progress_stride, default=1)
        ),
        accessor_mode=str(cfg.opts.config.accessor_mode),
    )
    score_state = _update_scores(score_state)
    m.s = score_state.scores
    m.sv = score_state.score_covariances
    phase_scores_sec = time.perf_counter() - score_start

    if cfg.rotate_each_iter:
        x_data, x_probe = _rotate_towards_pca(
            prepared=ctx.prepared,
            training=ctx.training,
            bias_state=ctx.bias_state,
            x_data=x_data,
            x_probe=x_probe,
            opts=cfg.opts,
            num_cpu=(
                cfg.runtime_threads.score_update_sparse
                if sp.issparse(x_data)
                else cfg.runtime_threads.score_update_dense
            ),
        )
        ctx.centering_state.x_data = x_data
        ctx.centering_state.x_probe = x_probe
        if bool(cfg.opts["bias"]):
            ctx.training.sparse_view_source = None
            ctx.training.sparse_csc = None

    return x_data, x_probe, phase_scores_sec


def _update_loadings_phase(ctx: IterationContext, x_data: Matrix) -> float:
    m = ctx.training.model
    cfg = ctx.cfg
    loadings_start = time.perf_counter()
    # Loading updates consume rows only; constructing a CSC here was wasted.
    loadings_x_csr = sp.csr_array(x_data, copy=False) if sp.issparse(x_data) else None
    m.a, m.av = _update_loadings(
        LoadingsUpdateState(
            x_data=x_data,
            mask=ctx.prepared.mask,
            scores=m.s,
            loading_covariances=m.av,
            score_covariances=m.sv,
            pattern_index=ctx.prepared.pattern_index,
            va=m.va,
            noise_var=float(m.noise_var),
            verbose=cfg.verbose,
            x_csr=loadings_x_csr,
            sparse_num_cpu=cfg.runtime_threads.loadings_update_sparse,
            dense_num_cpu=cfg.runtime_threads.loadings_update_dense,
            dense_use_complement=bool(cfg.opts.dense_loading_use_complement),
            cov_writeback_mode=str(cfg.opts.config.cov_writeback_mode),
            log_progress_stride=max(
                0, _int_opt(cfg.opts.config.log_progress_stride, default=1)
            ),
            accessor_mode=str(cfg.opts.config.accessor_mode),
        )
    )
    return time.perf_counter() - loadings_start


def _rms_phase(
    ctx: IterationContext, x_data: Matrix, x_probe: Matrix | None
) -> tuple[Matrix, Matrix | None, float, float, float]:
    cfg = ctx.cfg
    rms_start = time.perf_counter()
    rms, prms, err_mx, probe_err_mx = _recompute_rms(
        RmsContext(
            x_data=x_data,
            x_probe=x_probe,
            mask=ctx.prepared.mask,
            mask_probe=ctx.prepared.mask_probe,
            n_data=float(ctx.prepared.n_data),
            n_probe=int(ctx.prepared.n_probe),
            loadings=ctx.training.model.a,
            scores=ctx.training.model.s,
            num_cpu=cfg.runtime_threads.rms,
        )
    )
    ctx.training.err_mx = err_mx

    if str(cfg.opts.config.bias_update_order) == "post_factor":
        mu_before = ctx.training.model.mu.copy()
        x_data, x_probe = _bias_and_center(ctx)
        mu_increment = ctx.training.model.mu - mu_before
        probe = (
            ProbeMatrices(x=probe_err_mx, mask=ctx.prepared.mask_probe)
            if probe_err_mx is not None and ctx.prepared.mask_probe is not None
            else None
        )
        err_mx, probe_err_mx = subtract_mu(
            mu_increment,
            err_mx,
            ctx.prepared.mask,
            probe=probe,
            update_bias=bool(cfg.opts["bias"]),
        )
        ctx.training.err_mx = err_mx
        rms = _residual_rms(err_mx, ctx.prepared.n_data)
        prms = _residual_rms(probe_err_mx, ctx.prepared.n_probe)

    elapsed = time.perf_counter() - rms_start
    return x_data, x_probe, float(rms), float(prms), elapsed


def _noise_phase(ctx: IterationContext, rms: float) -> tuple[float, float]:
    m = ctx.training.model
    cfg = ctx.cfg
    noise_start = time.perf_counter()
    noise_state = NoiseState(
        loadings=m.a,
        scores=m.s,
        loading_covariances=m.av,
        score_covariances=m.sv,
        mu_variances=m.muv,
        pattern_index=ctx.prepared.pattern_index,
        n_data=float(ctx.prepared.n_data),
        noise_var=float(m.noise_var),
        sparse_num_cpu=cfg.runtime_threads.noise_sxv_sum,
        complement=cfg.opts.noise_complement,
    )
    noise_state, s_xv = _update_noise_variance(
        noise_state,
        float(rms),
        ctx.prepared.ix_obs,
        ctx.prepared.jx_obs,
        hp_v=float(cfg.hp_v),
    )
    m.noise_var = float(noise_state.noise_var)
    ctx.training.endpoint_s_xv = float(s_xv)
    if ctx.training.runtime_report is not None:
        report = ctx.training.runtime_report.get("noise_sufficient_statistics")
        if isinstance(report, dict):
            key = noise_state.statistics_mode + "_iterations"
            report[key] = _int_opt(report.get(key)) + 1
    ctx.bias_state.noise_var = float(m.noise_var)
    return float(s_xv), time.perf_counter() - noise_start


def _convergence_state(
    ctx: IterationContext,
    x_data: Matrix,
    s_xv: float,
) -> ConvergenceState:
    m = ctx.training.model
    cfg = ctx.cfg
    return ConvergenceState(
        opts=cfg.opts.copy(),
        x_data=x_data,
        loadings=m.a,
        scores=m.s,
        mu=m.mu,
        noise_var=float(m.noise_var),
        va=m.va,
        loading_covariances=_covariances_list(m.av),
        vmu=float(m.vmu),
        mu_variances=m.muv,
        score_covariances=_covariances_list(m.sv),
        pattern_index=ctx.prepared.pattern_index,
        mask=ctx.prepared.mask,
        s_xv=float(s_xv),
        n_data=float(ctx.prepared.n_data),
        time_start=float(ctx.training.time_start),
        lc=ctx.training.lc,
        loadings_old=ctx.training.a_old,
        dsph=ctx.training.dsph,
    )


def _record_endpoint_cost(ctx: IterationContext) -> None:
    """Evaluate the returned iteration's cost before final rotation/prior refresh."""
    training = ctx.training
    if training.endpoint_s_xv is None:
        return
    started = time.perf_counter()
    state = _convergence_state(ctx, ctx.prepared.x_data, training.endpoint_s_xv)
    state.opts["record_cost"] = True
    state.lc = {"cost": []}
    _append_cost_value(state)
    returned = int(training.lc.get("returned_iteration", 0))
    training.lc["cost"][returned] = state.lc["cost"][-1]
    if training.runtime_report is not None:
        training.runtime_report["cost_diagnostics"] = {
            "mode": "endpoint",
            "returned_iteration": returned,
            "endpoint_evaluations": 1,
            "elapsed_sec": time.perf_counter() - started,
        }


def _convergence_phase(
    ctx: IterationContext,
    x_data: Matrix,
    rms: float,
    prms: float,
    s_xv: float,
) -> tuple[str | None, float]:
    converge_start = time.perf_counter()
    lc, _, convmsg, a_old = _log_and_check_convergence(
        _convergence_state(ctx, x_data, s_xv),
        float(rms),
        float(prms),
    )
    ctx.training.lc = lc
    ctx.training.a_old = a_old
    return convmsg, time.perf_counter() - converge_start


def _iteration_step(ctx: IterationContext) -> None:
    """One full iteration of updates; mutates ``ctx.training`` in place."""
    iter_start = time.perf_counter()
    post_rotation = str(ctx.cfg.opts.config.variance_update_order) == "post_rotation"

    if not post_rotation:
        _update_hyperpriors_phase(ctx)

    if str(ctx.cfg.opts.config.bias_update_order) == "legacy":
        x_data, x_probe = _bias_and_center(ctx)
    else:
        x_data = ctx.centering_state.x_data
        x_probe = ctx.centering_state.x_probe

    x_data, x_probe, phase_scores_sec = _score_and_rotate(ctx, x_data, x_probe)
    if post_rotation:
        # Va and Vmu are re-estimated in the basis the loadings update will use.
        _update_hyperpriors_phase(ctx)
    phase_loadings_sec = _update_loadings_phase(ctx, x_data)
    x_data, x_probe, rms, prms, phase_rms_sec = _rms_phase(ctx, x_data, x_probe)
    s_xv, phase_noise_sec = _noise_phase(ctx, rms)
    convmsg, phase_converge_sec = _convergence_phase(
        ctx,
        x_data,
        rms,
        prms,
        s_xv,
    )
    phase_total_sec = time.perf_counter() - iter_start

    _append_phase_timings(
        ctx.training.lc,
        {
            "phase_scores_sec": phase_scores_sec,
            "phase_loadings_sec": phase_loadings_sec,
            "phase_rms_sec": phase_rms_sec,
            "phase_noise_sec": phase_noise_sec,
            "phase_converge_sec": phase_converge_sec,
            "phase_total_sec": phase_total_sec,
        },
    )

    # Store stop message internally to keep loop logic simple without touching
    # the public learning-curve schema.
    stop_now = _accept_convergence_stop(ctx, convmsg)
    ctx.training.lc.setdefault("_stop", []).append(float(stop_now))


def _accept_convergence_stop(ctx: IterationContext, convmsg: str | None) -> bool:
    """Apply the warmup gate and promote an accepted convergence reason.

    Returns:
        Whether the training loop should stop after this iteration.
    """
    cfg = ctx.cfg
    in_warmup = cfg.use_prior and ctx.iteration <= _int_opt(
        cfg.opts.config.niter_broadprior
    )
    if in_warmup:
        # Warmup criteria are diagnostic only. They must not leak a reason or
        # patience credit into the first eligible post-warmup iteration.
        ctx.training.lc.pop("_candidate_convergence_reason", None)
        ctx.training.lc["_criterion_patience"] = {}
        return False
    if not convmsg:
        return False

    reason = ctx.training.lc.pop("_candidate_convergence_reason", None)
    if reason is not None:
        ctx.training.lc["_convergence_reason"] = reason
    if cfg.verbose:
        logger.info("%s", convmsg)
    return True


def _append_phase_timings(
    lc: LearningCurve,
    timings: Mapping[PhaseTimingKey, float],
) -> None:
    for key, value in timings.items():
        lc.setdefault(key, [0.0])
        lc[key].append(max(0.0, float(value)))


def _score_sparse_views(
    training: TrainingState, x_data: Matrix
) -> tuple[sp.csr_array | None, sp.csc_array | None]:
    if not sp.issparse(x_data):
        return None, None
    if training.sparse_view_source is not x_data or training.sparse_csc is None:
        x_csr, training.sparse_csc = _coerce_sparse_views(x_data)
        training.sparse_view_source = x_data
        return x_csr, training.sparse_csc
    return sp.csr_array(x_data, copy=False), training.sparse_csc


def _coerce_sparse_views(
    x_data: Matrix,
) -> tuple[sp.csr_array | None, sp.csc_array | None]:
    if not sp.issparse(x_data):
        return None, None

    x_csr = x_data if is_csr(x_data) else sp.csr_array(x_data)
    return x_csr, x_csr.tocsc()


def _rotate_towards_pca(  # noqa: PLR0913
    *,
    prepared: PreparedProblem,
    training: TrainingState,
    bias_state: BiasState,
    x_data: Matrix,
    x_probe: Matrix | None,
    opts: Mapping[str, object],
    num_cpu: int,
) -> tuple[Matrix, Matrix | None]:
    """Apply rotate-to-PCA step.

    Returns the (possibly re-centered) x_data and x_probe so the caller can keep
    a consistent view of the centered matrices.

    Returns:
        Tuple of rotated ``(x_data, x_probe)`` with bias adjustment applied.
    """
    m = training.model
    mu_before = m.mu.copy()

    rot_ctx = RotationContext(
        loadings=m.a,
        loading_covariances=m.av,
        scores=m.s,
        score_covariances=m.sv,
        mu=m.mu,
        pattern_index=prepared.pattern_index,
        obs_patterns=prepared.obs_patterns,
        bias_enabled=bool(opts["bias"]),
        num_cpu=num_cpu,
    )
    m.a, m.av, m.s, m.sv, m.mu = _final_rotation(rot_ctx)

    if not bool(opts["bias"]):
        return x_data, x_probe

    d_mu_iter = m.mu - mu_before
    probe_container = (
        ProbeMatrices(x=x_probe, mask=prepared.mask_probe)
        if x_probe is not None and prepared.mask_probe is not None
        else None
    )
    x_new, probe_new = subtract_mu(
        d_mu_iter,
        x_data,
        prepared.mask,
        probe=probe_container,
        update_bias=True,
    )
    bias_state.mu = m.mu
    return x_new, probe_new


def _maybe_finalize_rotation(
    *,
    prepared: PreparedProblem,
    training: TrainingState,
    opts: Mapping[str, object],
) -> TrainingState:
    if bool(opts["rotate2pca"]):
        return training

    m = training.model
    rot_ctx = RotationContext(
        loadings=m.a,
        loading_covariances=m.av,
        scores=m.s,
        score_covariances=m.sv,
        mu=m.mu,
        pattern_index=prepared.pattern_index,
        obs_patterns=prepared.obs_patterns,
        bias_enabled=bool(opts["bias"]),
    )
    m.a, m.av, m.s, m.sv, m.mu = _final_rotation(rot_ctx)
    return training


def _restore_original_shape(
    *, prepared: PreparedProblem, training: TrainingState
) -> FinalState:
    """Undo row/column removal performed during preparation.

    Returns:
        FinalState containing parameters expanded back to original dimensions.
    """
    m = training.model
    a, av, s, sv, mu, muv = (
        m.a,
        _covariances_list(m.av),
        m.s,
        _covariances_list(m.sv),
        m.mu,
        m.muv,
    )
    pattern_index: IndexArray | list[int] | None = prepared.pattern_index

    row_idx = (
        prepared.row_idx
        if prepared.row_idx is not None
        else np.arange(prepared.n_features, dtype=int)
    )
    col_idx = (
        prepared.col_idx
        if prepared.col_idx is not None
        else np.arange(prepared.n_samples, dtype=int)
    )

    if prepared.n_features < prepared.n1x:
        a, av_out = _add_m_rows(a, av, row_idx, prepared.n1x, m.va)
        av = cast("list[Float64Array]", av_out)
        mu, muv_out = _add_m_rows(mu, muv, row_idx, prepared.n1x, float(m.vmu))
        muv = cast("Float64Array", muv_out)

    if prepared.n_samples < prepared.n2x:
        s, sv_out, pattern_index = _add_m_cols(
            s, sv, col_idx, prepared.n2x, pattern_index
        )
        sv = cast("list[Float64Array]", sv_out)
        if isinstance(pattern_index, list):
            pattern_index_out: IndexArray | None = np.asarray(pattern_index, dtype=int)
        elif pattern_index is None:
            pattern_index_out = None
        else:
            pattern_index_out = np.asarray(pattern_index, dtype=int)
        pattern_index = pattern_index_out

    # Ensure FinalState receives ndarray or None.
    if isinstance(pattern_index, list):
        pattern_index_final: IndexArray | None = np.asarray(pattern_index, dtype=int)
    elif pattern_index is None:
        pattern_index_final = None
    else:
        pattern_index_final = np.asarray(pattern_index, dtype=int)
    pattern_index = pattern_index_final

    return FinalState(
        a=a,
        s=s,
        mu=mu,
        noise_var=float(m.noise_var),
        av=av,
        sv=sv,
        pattern_index=pattern_index,
        muv=muv,
        va=m.va,
        vmu=float(m.vmu),
        lc=training.lc,
        runtime_report=training.runtime_report,
    )


def _reconstruct_data(
    a: Float64Array, s: Float64Array, mu: Float64Array
) -> Float64Array:
    """
    Reconstruct data matrix using loadings, scores, and bias.

    Args:
        a: Loadings matrix of shape (n_features, n_components).
        s: Scores matrix of shape (n_components, n_samples).
        mu: Bias vector of shape (n_features,) or (n_features, 1).

    Returns:
        Reconstructed data matrix of shape (n_features, n_samples).
    """
    mu_arr = np.asarray(mu, dtype=float)
    if mu_arr.ndim == 1:
        mu_arr = mu_arr[:, None]

    recon = np.asarray(a, dtype=float) @ np.asarray(s, dtype=float)
    if mu_arr.size:
        recon += mu_arr
    return recon  # type: ignore[no-any-return]


def _marginal_variance(final: FinalState) -> Float64Array:
    """
    Compute marginal variance for each observed entry.

    Vectorized version of the legacy MATLAB reference:
    ``Vr(i,j) = a_i Sv_j a_i' + s_j' Av_i s_j + sum(sum(Sv_j .* Av_i)) + Muv(i)``.

    Args:
        final: Final state containing loadings, scores, covariances, and masks.

    Returns:
        Marginal variance matrix of shape (n_features, n_samples).
    """
    return marginal_variance(final)


def _explained_variance(
    xrec: Float64Array,
    n_components: int,
    *,
    solver: str = "auto",
    gram_ratio: float = 4.0,
) -> tuple[Float64Array, Float64Array]:
    """Compute per-component explained variance from the reconstruction.

    Mirrors the legacy MATLAB workflow (eigenvalues of cov(Xrec')).
    Returns raw eigenvalues and their normalized ratios.

    Returns:
        Tuple of (eigenvalues, explained variance ratios) truncated to
        ``n_components`` entries each. Empty arrays are returned when no
        variance can be computed.
    """
    if xrec.size == 0 or n_components <= 0:
        empty = np.zeros((0,), dtype=float)
        return empty, empty

    xrec_arr = np.asarray(xrec, dtype=float)
    n_features, n_samples = xrec_arr.shape

    solver_norm = str(solver).strip().lower()
    if solver_norm not in {"auto", "svd", "gram"}:
        solver_norm = "auto"

    if n_samples > 1 and n_features > n_samples:
        x_centered = xrec_arr - np.mean(xrec_arr, axis=1, keepdims=True)
        eigvals_sorted = _explained_variance_tall(
            x_centered=x_centered,
            solver=solver_norm,
            gram_ratio=gram_ratio,
        )
    else:
        cov = np.cov(xrec_arr)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals_sorted = np.flip(np.sort(np.real(eigvals)))

    eigvals_sorted = np.maximum(eigvals_sorted, 0.0)

    eigvals_top = eigvals_sorted[:n_components]
    total = float(np.sum(eigvals_sorted))
    ratios = np.zeros_like(eigvals_top) if total <= 0.0 else eigvals_top / total

    return eigvals_top, ratios


def _explained_variance_from_factors(  # noqa: PLR0914
    loadings: Float64Array,
    scores: Float64Array,
    n_components: int,
) -> tuple[Float64Array, Float64Array]:
    """Compute reconstruction variance from a small exact factorization.

    Centering ``loadings @ scores + mean`` across samples removes the mean
    term. Thin QR factorizations leave orthonormal outer factors, so the
    nonzero singular values are those of ``R_loadings @ R_scores.T``.

    Returns:
        Raw eigenvalues and normalized explained-variance ratios.

    Raises:
        ValueError: If the factor dimensions are incompatible.
    """
    a = np.asarray(loadings, dtype=float)
    s = np.asarray(scores, dtype=float)
    if a.ndim != 2 or s.ndim != 2 or a.shape[1] != s.shape[0]:
        msg = "loadings and scores must be compatible 2-D factor matrices"
        raise ValueError(msg)
    if n_components <= 0 or a.size == 0 or s.size == 0:
        empty = np.zeros((0,), dtype=float)
        return empty, empty

    n_samples = s.shape[1]
    output_size = min(n_components, a.shape[0], n_samples)
    if n_samples <= 1:
        zeros = np.zeros((output_size,), dtype=float)
        return zeros, zeros.copy()

    centered_scores = s - np.mean(s, axis=1, keepdims=True)
    _, r_loadings = np.linalg.qr(a, mode="reduced")
    _, r_scores = np.linalg.qr(centered_scores.T, mode="reduced")
    core = r_loadings @ r_scores.T
    singular_values = np.linalg.svd(core, compute_uv=False)
    eigvals = np.maximum((singular_values**2) / float(n_samples - 1), 0.0)
    eigvals_top = eigvals[:output_size]
    total = float(np.sum(eigvals))
    ratios = np.zeros_like(eigvals_top) if total <= 0.0 else eigvals_top / total
    return eigvals_top, ratios


def _explained_variance_tall(
    *,
    x_centered: Float64Array,
    solver: str,
    gram_ratio: float,
) -> Float64Array:
    n_features, n_samples = x_centered.shape
    safe_ratio = gram_ratio if gram_ratio > 0.0 else 3.0
    feature_sample_ratio = n_features / float(max(n_samples, 1))
    use_gram = solver == "gram" or (
        solver == "auto" and feature_sample_ratio >= safe_ratio
    )

    if use_gram:
        gram = (x_centered.T @ x_centered) / float(n_samples - 1)
        eigvals = np.linalg.eigvalsh(gram)
        return np.flip(np.sort(np.real(eigvals)))

    singular_values = np.linalg.svd(x_centered, compute_uv=False)
    return np.asarray((singular_values**2) / float(n_samples - 1), dtype=np.float64)


def _last_metric(lc: LearningCurve, key: NumericTraceKey) -> float:
    values = lc.get(key, [])
    if not values:
        return float("nan")
    try:
        return float(values[-1])
    except (TypeError, ValueError):
        return float("nan")


def _returned_metric(lc: LearningCurve, key: NumericTraceKey) -> float:
    """Return a metric aligned with the model state returned to the caller."""
    values = lc.get(key, [])
    returned = lc.get("returned_iteration")
    if isinstance(returned, int) and 0 <= returned < len(values):
        try:
            return float(values[returned])
        except (TypeError, ValueError):
            return float("nan")
    return _last_metric(lc, key)


def _pack_result(  # noqa: PLR0913
    final: FinalState,
    *,
    include_diagnostics: bool = True,
    max_dense_bytes: int | None = 2_000_000_000,
    explained_var_solver: str = "auto",
    explained_var_gram_ratio: float = 4.0,
    runtime_report: dict[str, object] | None = None,
    settings: dict[str, object] | None = None,
) -> PCAResult:
    """Pack final values into the historical PCA_FULL result dictionary.

    Returns:
        Dictionary mirroring the legacy MATLAB output structure.
    """
    if include_diagnostics:
        check_dense_output_budget(
            (final.a.shape[0], final.s.shape[1]),
            max_dense_bytes,
            arrays=3,
            operation="Fit diagnostics",
        )
        xrec = _reconstruct_data(final.a, final.s, final.mu)
        vr = _marginal_variance(final)
        # Predictive variance for a new observed entry adds the observation
        # noise variance to the latent-reconstruction (mean) uncertainty.
        vr_pred = vr + float(final.noise_var)
        if explained_var_solver == "auto":
            ev, evr = _explained_variance_from_factors(
                final.a,
                final.s,
                final.a.shape[1],
            )
        else:
            ev, evr = _explained_variance(
                xrec,
                final.a.shape[1],
                solver=explained_var_solver,
                gram_ratio=explained_var_gram_ratio,
            )
    else:
        xrec = None
        vr = None
        vr_pred = None
        ev = None
        evr = None

    lc = final.lc

    return {
        "A": final.a,
        "S": final.s,
        "Mu": final.mu,
        "V": float(final.noise_var),
        "Av": final.av,
        "Sv": final.sv,
        "Isv": final.pattern_index,
        "Muv": final.muv,
        "Va": final.va,
        "Vmu": float(final.vmu),
        "lc": final.lc,
        "Xrec": xrec,
        "Vr": vr,
        "Vpred": vr_pred,
        "ExplainedVar": ev,
        "ExplainedVarRatio": evr,
        "RMS": _returned_metric(lc, "rms"),
        "PRMS": _returned_metric(lc, "prms"),
        "Cost": _returned_metric(lc, "cost"),
        "BestProbeIteration": lc.get("best_probe_iteration"),
        "BestProbeRMS": lc.get("best_probe_rms"),
        "ReturnedIteration": lc.get("returned_iteration"),
        "cv": {
            "A": final.av,
            "S": final.sv,
            "Isv": final.pattern_index,
            "Mu": final.muv,
        },
        "hp": {"Va": final.va, "Vmu": float(final.vmu)},
        "RuntimeReport": runtime_report,
        "Settings": settings or {},
    }


# ---------------------------------------------------------------------------
# Options + algorithm selection (publicly relied upon)
# ---------------------------------------------------------------------------


def _validate_convergence_opts(opts: dict[str, object]) -> None:
    """Validate ``criterion_order`` and ``convergence_criteria`` in *opts*.

    Raises:
        TypeError: If the values have wrong types.
        ValueError: If unknown criterion names are supplied.
    """
    crit_order = opts.get("criterion_order")
    if crit_order is not None:
        if not isinstance(crit_order, (list, tuple)):
            msg = "criterion_order must be a list of criterion names."
            raise TypeError(msg)
        unknown = set(crit_order) - _VALID_CRITERION_NAMES
        if unknown:
            msg = (
                "Unknown criterion name(s) in "
                f"criterion_order: {sorted(unknown)}. "
                f"Valid names: {sorted(_VALID_CRITERION_NAMES)}"
            )
            raise ValueError(msg)

    conv_criteria = opts.get("convergence_criteria")
    if conv_criteria is not None:
        if not isinstance(conv_criteria, dict):
            msg = (
                "convergence_criteria must be a dict mapping criterion names to bools."
            )
            raise TypeError(msg)
        unknown = set(conv_criteria) - _VALID_CRITERION_NAMES
        if unknown:
            msg = (
                "Unknown criterion name(s) in "
                f"convergence_criteria: {sorted(unknown)}. "
                f"Valid names: {sorted(_VALID_CRITERION_NAMES)}"
            )
            raise ValueError(msg)
        if any(
            not isinstance(value, (bool, np.bool_)) for value in conv_criteria.values()
        ):
            msg = "convergence_criteria values must be booleans"
            raise TypeError(msg)
        opts["convergence_criteria"] = {
            name: bool(value) for name, value in conv_criteria.items()
        }


def _typed_solver_options(values: MutableMapping[str, object]) -> SolverOptions:
    """Retain typed state or adapt an internal legacy-helper mapping.

    Returns:
        The original typed state, or a normalized compatibility record.
    """
    return (
        values
        if isinstance(values, SolverOptions)
        else _solver_options_from_raw(values)
    )


def _checked_option_kwargs(
    values: Mapping[str, object], defaults: Mapping[str, object]
) -> dict[str, object]:
    """Reject unknown names and separate explicitly supported internal metadata.

    Returns:
        User option values with private orchestration metadata removed.

    Raises:
        TypeError: An option name is not recognized.
    """
    metadata = {"_num_cpu_user_set", "_runtime_preflight"}
    unknown = sorted(
        name
        for name in values
        if name.lower() not in defaults and name.lower() not in metadata
    )
    if unknown:
        msg = f"Unknown pca_full option(s): {', '.join(unknown)}"
        raise TypeError(msg)
    return {
        name: value for name, value in values.items() if name.lower() not in metadata
    }


def _solver_options_from_raw(values: Mapping[str, object]) -> SolverOptions:
    """Create per-fit typed state from the validated keyword compatibility path.

    Returns:
        Immutable typed configuration and separately owned mutable metadata.
    """
    runtime_keys = {
        "_dense_score_use_complement",
        "_dense_loading_use_complement",
        "_noise_complement",
        "_runtime_preflight",
    }
    normalized = _build_options({
        name: value for name, value in values.items() if name not in runtime_keys
    })
    if "_num_cpu_user_set" in values:
        normalized["_num_cpu_user_set"] = values["_num_cpu_user_set"]
    config = _from_normalized(normalized)
    result = SolverOptions(
        config, num_cpu_user_set=bool(normalized.get("_num_cpu_user_set", False))
    )
    for name in runtime_keys:
        if name in values:
            result[name] = values[name]
    return result


def _resolve_angle_rule(value: object, compat_mode: str) -> str:
    """Resolve what the angle criterion requires before it may stop a fit.

    Returns:
        ``"subspace"`` or ``"stable"``.

    Raises:
        ValueError: If the rule is unknown.
    """
    rule = str(value).strip().lower()
    if rule == AngleRule.AUTO:
        legacy = compat_mode == CompatMode.STRICT_LEGACY
        return AngleRule.SUBSPACE.value if legacy else AngleRule.STABLE.value
    if rule not in {AngleRule.SUBSPACE, AngleRule.STABLE}:
        msg = (
            "angle_rule must be one of {'auto', 'subspace', 'stable'} "
            f"(got {value!r})."
        )
        raise ValueError(msg)
    return rule


def _build_options(  # noqa: PLR0915 - centralized option normalization
    kwargs: Mapping[str, object],
) -> dict[str, object]:
    """Merge user kwargs with defaults using _options (case-insensitive).

    Returns:
        Options dictionary after applying defaults and user overrides.

    Raises:
        ValueError: If ``compat_mode`` is not one of
            ``{"strict_legacy", "modern"}``, or if unknown criterion
            names are supplied.
    """
    opts_default: dict[str, object] = {
        "init": "random",
        "maxiters": 1000,
        "bias": True,
        "max_dense_bytes": 2_000_000_000,
        "uniquesv": False,
        "auto_pattern_masked": False,
        "angle_every": 1,
        "minangle": 1e-8,
        "angle_rule": "auto",
        "algorithm": "vb",
        "niter_broadprior": 100,
        "hp_va": 0.001,
        "hp_vb": 0.001,
        "hp_v": 0.001,
        "va_init": 1000.0,
        "random_state": None,
        "earlystop": False,
        "rmsstop": np.array([100, 1e-4, 1e-3]),
        "cfstop": np.array([]),
        "cfstop_rel": None,
        "cfstop_curv": None,
        "record_cost": False,
        "cost_diagnostics": "trace",
        "record_prior_trace": False,
        "composite_stop": None,
        "patience": 1,
        "criterion_order": None,
        "convergence_criteria": None,
        "verbose": 1,
        "num_cpu": None,
        "num_cpu_score_update": None,
        "num_cpu_loadings_update": None,
        "num_cpu_noise_update": None,
        "num_cpu_rms": None,
        "runtime_tuning": "safe",
        "runtime_profile": None,
        "dense_sufficient_statistics": "auto",
        "noise_sufficient_statistics": "auto",
        "masked_batch_size": 0,
        "cov_writeback_mode": None,
        "log_progress_stride": None,
        "accessor_mode": None,
        "xprobe": None,
        "rotate2pca": True,
        "display": False,
        "bias_update_order": "auto",
        "variance_update_order": "auto",
        "compat_mode": "strict_legacy",
        "return_diagnostics": True,
        "runtime_report": False,
        "explained_var_solver": "auto",
        "explained_var_gram_ratio": 4.0,
    }

    opts, wrnmsg = _options(
        opts_default, **_checked_option_kwargs(kwargs, opts_default)
    )
    normalize_scalars(opts)
    opts["_num_cpu_user_set"] = opts["num_cpu"] is not None

    compat_mode_raw = opts.get("compat_mode", "strict_legacy")
    compat_mode = str(compat_mode_raw).strip().lower()
    if compat_mode not in _ALLOWED_COMPAT_MODES:
        msg = (
            "compat_mode must be one of {'strict_legacy', 'modern'} "
            f"(got {compat_mode_raw!r})."
        )
        raise ValueError(msg)
    opts["compat_mode"] = compat_mode

    opts["angle_rule"] = _resolve_angle_rule(
        opts.get("angle_rule", "auto"), compat_mode
    )

    bias_order_raw = str(opts.get("bias_update_order", "auto"))
    bias_order = bias_order_raw.strip().lower()
    if bias_order == "auto":
        bias_order = "legacy" if compat_mode == "strict_legacy" else "post_factor"
    if bias_order not in {
        mode.value for mode in BiasUpdateOrder if mode is not BiasUpdateOrder.AUTO
    }:
        msg = (
            "bias_update_order must be one of {'auto', 'legacy', 'post_factor'} "
            f"(got {bias_order_raw!r})."
        )
        raise ValueError(msg)
    opts["bias_update_order"] = bias_order
    variance_order_raw = str(opts.get("variance_update_order", "auto"))
    variance_order = variance_order_raw.strip().lower()
    if variance_order == "auto":
        variance_order = "legacy" if compat_mode == "strict_legacy" else "post_rotation"
    if variance_order not in {
        mode.value
        for mode in VarianceUpdateOrder
        if mode is not VarianceUpdateOrder.AUTO
    }:
        msg = (
            "variance_update_order must be one of "
            f"{{'auto', 'legacy', 'post_rotation'}} (got {variance_order_raw!r})."
        )
        raise ValueError(msg)
    opts["variance_update_order"] = variance_order
    opts["angle_every"] = max(1, _int_opt(opts.get("angle_every", 1), default=1))
    opts["return_diagnostics"] = int(bool(opts.get("return_diagnostics", 1)))
    opts = apply_runtime_policy_defaults(opts)

    dense_statistics_raw = str(opts.get("dense_sufficient_statistics", "auto"))
    dense_statistics = dense_statistics_raw.strip().lower()
    if dense_statistics not in {mode.value for mode in StatisticsMode}:
        msg = (
            "dense_sufficient_statistics must be one of "
            "{'auto', 'observed', 'complement'} "
            f"(got {dense_statistics_raw!r})."
        )
        raise ValueError(msg)
    opts["dense_sufficient_statistics"] = dense_statistics
    opts["noise_sufficient_statistics"] = normalize_noise_statistics(
        opts.get("noise_sufficient_statistics", "auto")
    )

    solver_raw = str(opts.get("explained_var_solver", "auto"))
    solver = solver_raw.strip().lower()
    if solver not in {mode.value for mode in ExplainedVarianceSolver}:
        msg = (
            "explained_var_solver must be one of {'auto', 'svd', 'gram'} "
            f"(got {solver_raw!r})."
        )
        raise ValueError(msg)
    opts["explained_var_solver"] = solver

    if opts["explained_var_gram_ratio"] is None:
        opts["explained_var_gram_ratio"] = 4.0

    _validate_convergence_opts(opts)
    _disable_unavailable_slowing_down(opts)
    _validate_cost_diagnostics(opts)

    if wrnmsg:
        logger.warning("pca_full options warning: %s", wrnmsg)
    return opts


def _validate_cost_diagnostics(opts: dict[str, object]) -> None:
    """Resolve diagnostic mode without disabling cost-consuming events.

    Raises:
        ValueError: If the mode is unknown or requires a missing cost trace.
    """
    mode = str(opts.get("cost_diagnostics", "trace")).strip().lower()
    if mode not in {item.value for item in CostDiagnostics}:
        msg = "cost_diagnostics must be 'trace' or 'endpoint'"
        raise ValueError(msg)
    opts["cost_diagnostics"] = mode
    if mode == "endpoint" and _cost_trace_required(opts):
        msg = (
            "cost_diagnostics='endpoint' requires record_cost=False and no "
            "enabled cost-dependent stopping criteria"
        )
        raise ValueError(msg)


def _disable_unavailable_slowing_down(opts: dict[str, object]) -> None:
    """Resolve the inert legacy criterion without mutating caller-owned options."""
    supplied = opts.get("convergence_criteria")
    enabled = dict(supplied) if isinstance(supplied, dict) else {}
    if enabled.get("slowing_down", False):
        warnings.warn(
            "slowing_down has no event counter in the live fitter and is disabled. "
            "Set convergence_criteria['slowing_down']=False; use a supported "
            "criterion or maxiters to control stopping.",
            UserWarning,
            stacklevel=3,
        )
    enabled["slowing_down"] = False
    opts["convergence_criteria"] = enabled


def _select_algorithm(opts: Mapping[str, object]) -> tuple[bool, bool]:
    """Decode algorithm mode into (use_prior, use_postvar).

    Returns:
        Tuple ``(use_prior, use_postvar)`` decoded from ``opts['algorithm']``.

    Raises:
        ValueError: If ``algorithm`` is not one of {"ppca", "map", "vb"}.
    """
    # Preserve the legacy normalization contract: lowercasing without stripping.
    try:
        algorithm = Algorithm(str(opts["algorithm"]).lower())
    except ValueError:
        msg = f"Wrong value of the argument 'algorithm': {opts['algorithm']}"
        raise ValueError(msg) from None
    if algorithm is Algorithm.PPCA:
        return False, False
    if algorithm is Algorithm.MAP:
        return True, False
    return True, True


def _warn_if_no_post_warmup_window(
    opts: Mapping[str, object], *, use_prior: bool
) -> None:
    """Warn when the hard cap prevents any eligible convergence stop."""
    if not use_prior:
        return
    maxiters = _int_opt(opts.get("maxiters", 0))
    warmup = _int_opt(opts.get("niter_broadprior", 0))
    if maxiters > warmup:
        return
    warnings.warn(
        f"maxiters={maxiters} does not exceed niter_broadprior={warmup}; "
        "convergence stops are suppressed throughout warmup, so this fit "
        "will exhaust its iteration budget. Increase maxiters or shorten "
        "niter_broadprior.",
        RuntimeWarning,
        stacklevel=3,
    )
