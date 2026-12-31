# Convergence Criteria

Each fit run (including every candidate $k$ tried in `select_n_components`)
iterates the EM loop until one of the following criteria triggers or `maxiters`
is reached.

## Criteria (evaluated in priority order)

### 1. Subspace angle — `minangle`

Stops when the principal angle between successive loading matrices falls below
the threshold and, by default, the fit has otherwise settled.

The angle compares only the *directions* spanned by the loadings. It does not
change when a component shrinks, and it is always zero once the loadings span
the whole feature space, as they do when `n_components` equals the number of
features or exceeds the rank of one-hot indicators. With
`angle_rule="stable"`, the criterion therefore also requires the relative
change per iteration of both $AA^\top$ ($A$ is the loading matrix) and the
noise variance to be at most `1e-8`, and no component to be growing by more
than 0.1% per iteration. The last check keeps a component that is recovering
from near zero from being missed because it is still small. Loosening
`minangle` does not loosen these checks. If the RMS plateau rule is turned off
as well, slowly settling fits can therefore run until `maxiters`.

A fit whose signal has vanished has nothing left to settle, so the checks are
skipped when all of these hold: the loadings are not growing, their squared
norm is at most `1e-8` times the noise variance, and the noise variance changes
by at most 1% per iteration.

| Option | Default | Description |
|--------|---------|-------------|
| `minangle` | `1e-8` | Angle threshold in radians |
| `angle_rule` | `"auto"` | `"stable"`, or `"subspace"` to use the angle alone. `"auto"` is `"stable"` in modern mode and `"subspace"` in strict legacy mode |

Releases before 0.6 always used the angle alone. Pass `angle_rule="subspace"`
to reproduce their stopping behavior.

### 2. Early stopping on probe RMS — `earlystop`

When a probe set is provided (via `xprobe` or `xprobe_fraction`), stops if the
probe RMS starts increasing (overfitting signal). The returned factors are
restored to the lowest-probe-RMS state; the complete trace remains available,
with `best_probe_iteration_`, `best_probe_rms_`, and `returned_iteration_`
identifying the selected state.

| Option | Default | Description |
|--------|---------|-------------|
| `earlystop` | `False` | Enable probe-based early stopping |

### 3. RMS plateau — `rmsstop`

Compares the current RMS to the value `window` iterations ago. Stops if RMS did
not worsen and the absolute change is below `abs_tol` or the relative change is
below `rel_tol`.

| Option | Default | Description |
|--------|---------|-------------|
| `rmsstop` | `[100, 1e-4, 1e-3]` | `[window, abs_tol, rel_tol]` |

### 4. Cost / ELBO plateau — `cfstop`

Same interpretation as `rmsstop` but applied to the variational cost (negative
ELBO).

| Option | Default | Description |
|--------|---------|-------------|
| `cfstop` | `[]` (disabled) | `[window, abs_tol, rel_tol]` |

### 5. Relative ELBO decrease — `cfstop_rel`

Stops when the fractional improvement in variational free energy (negative
ELBO, so lower is better) drops below a threshold. A worsening step does not
count as convergence.

| Option | Default | Description |
|--------|---------|-------------|
| `cfstop_rel` | disabled | Relative improvement threshold |

### 6. ELBO curvature — `cfstop_curv`

Stops only when the current free-energy slope and its second difference are
both smaller than the threshold. Requiring a small slope prevents a constant
but steep descent (zero curvature) from being mistaken for convergence, and a
worsening step does not satisfy the criterion.

| Option | Default | Description |
|--------|---------|-------------|
| `cfstop_curv` | disabled | Joint absolute slope and curvature threshold |

### 7. Composite criteria — `composite_stop`

Require multiple criteria to trigger simultaneously. Pass a dict specifying
which criteria must all be satisfied:

```python
from vbpca_py import VBPCA

model = VBPCA(
    n_components=5,
    composite_stop={"angle": 1e-4, "rms": 1e-3, "elbo_rel": 1e-4},
)
```

The valid keys are `angle`, `rms`, and `elbo_rel`; each value is a scalar
threshold. `angle` compares the angle alone here; `angle_rule` does not apply.
The `rms` and `elbo_rel` checks require a non-worsening final step.

## Patience

All criteria support a **criterion-specific patience window**: the same
criterion must be satisfied for $N$ consecutive eligible iterations before
convergence is declared. Alternating hits from different criteria are tracked
separately and cannot jointly satisfy patience.

| Option | Default | Description |
|--------|---------|-------------|
| `patience` | `1` | Consecutive iterations required |

## Other stopping conditions

- **Hard cap:** `maxiters` (default 1000).
- **Broad-prior warmup:** during the first `niter_broadprior` iterations (default
  100), stopping messages are suppressed when `use_prior` is active, allowing the
  model to settle before ARD engages.

A fit that reaches `maxiters` without accepting a criterion reports
`convergence_reason_ == "maxiters"` and `converged_ == False`. Probe-based early
stopping also sets `converged_ == False` because it terminates for validation
rather than numerical convergence. VBPCA warns whenever the resolved options have
`maxiters <= niter_broadprior`: that configuration leaves no eligible
post-warmup iteration in which a convergence criterion can stop the fit.

The `slowing_down` criterion from the MATLAB implementation is unavailable:
it needs a backtracking counter that the fitter does not provide. Recommended
and resolved options disable it. An explicit `True` request emits a warning
and is treated as `False`, without modifying the caller's dictionary; because
the rule never fired, fits are unchanged. `criterion_available_slowing_down`
is zero throughout the learning curve, which distinguishes an unavailable
criterion from one that was evaluated and did not fire.

A stopping criterion being met does not show that the posterior mean and
variance have stabilized, or that predictions are calibrated. The
[convergence how-to](../howto/convergence.md#compare-with-a-fixed-iteration-reference)
shows how to check a fit against a fixed-iteration reference.

## Criterion ordering — `criterion_order`

Individual criteria have **OR semantics** by default. Criteria are evaluated in
a fixed priority order (angle first), and the first eligible
criterion whose own patience streak is complete wins. Reordering determines
the winner when multiple criteria are ready on the same iteration; it does not
require an earlier criterion to converge before a later one may stop the fit.
Use `composite_stop` and disable its individual constituents when AND semantics
are required.

| Option | Default | Description |
|--------|---------|-------------|
| `criterion_order` | `None` (use default) | List of criterion names in priority order |

Valid criterion names: `angle`, `earlystop`, `rms_plateau`, `cost`,
`composite`, `slowing_down`.

The learning curve records a numeric `criterion_satisfied_<name>` trace for
every criterion, including disabled or nonwinning criteria. Cost rules also
have separate `criterion_satisfied_cost_plateau`,
`criterion_satisfied_cfstop_rel`, and `criterion_satisfied_cfstop_curv` traces.
These traces allow counterfactual stopping policies to be compared after a
long-running fit.

## Per-criterion enable/disable — `convergence_criteria`

Selectively disable individual criteria without zeroing their thresholds.
Disabled criteria are still evaluated for diagnostics but excluded from the
stop decision.

| Option | Default | Description |
|--------|---------|-------------|
| `convergence_criteria` | `None` (all enabled) | Dict mapping criterion names to booleans |
