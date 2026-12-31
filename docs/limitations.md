# Assumptions and limitations

## Statistical assumptions

The [algorithm](concepts/algorithm.md) is a linear Gaussian factor model with
isotropic observation noise. Loadings and sample scores receive Gaussian
variational distributions; their factorization approximates the joint
posterior. This factorization omits posterior dependence between loading and
score blocks even though each latent vector can retain a full covariance.
The returned variances are model-based approximations, not a
guarantee of calibrated intervals on a new dataset. Rotation and sign choices
also limit the interpretation of individual latent coordinates.

Missing entries contribute no observation-likelihood term. The fit does not
estimate a missingness model. Ignoring missingness is justified under an
appropriate missing-at-random mechanism with distinct model and missingness
parameters (and the corresponding prior distinctness in a Bayesian analysis);
those conditions are assumptions to assess for the application.
Missing-not-at-random sampling can bias fitted structure and reconstructions.
Native handling of NaNs does not resolve that problem.

Categorical preprocessing produces numerical indicators, and ordinal encoding
uses the declared level-index scale. Their numerical spacing and weights enter
the same Gaussian model; ordinal distances are not learned automatically.
These encoded values are fitted by
the same Gaussian factor model. Decoded category probabilities are clipped
and normalized approximations, not a fitted categorical likelihood or an
established calibration result. Use the original-variable validation target
when that is what you intend to predict; see [model selection](concepts/model-selection.md).

The priors and starting values are absolute numbers that suit features with
standard deviations near one. In three simulated tables, multiplying
standardized data by 1000 or by 0.001 removed or badly distorted the signal,
and factors of 0.1 and 300 already changed the retained components in some.
`VBPCA`, `select_n_components` and `cross_validate_components` warn when the
overall standard deviation is outside 0.05 to 100. This is a rough guide: no
warning does not mean that the scale is suitable, and features on very different
scales are not detected. Standardize continuous features first. Changing
`va_init` alone does not correct for small values.

Initialization can lead to different local solutions. Repeat seeds and compare
held-out prediction as appropriate. A heuristic stopping event, including an
RMS plateau, does not establish posterior stability. Compare relevant means,
variances and diagnostics against a longer or more stringent fit; the
[uncertainty example](tutorials/posterior-uncertainty.md) demonstrates one
bounded comparison, not a general stopping guarantee.

## Computational scope

Costs depend on sample count, feature count, rank, observation pattern and
thread configuration. Per-sample and per-feature latent covariance matrices
contain rank-squared blocks; `FactorialVBPCA` avoids them with a different
posterior approximation. Sparse observation storage does not make every
output sparse: reconstructions and cellwise variance arrays can be large dense
objects. Measure the intended workload and use the [runtime guide](howto/runtime-tuning.md)
rather than assuming a speed or memory advantage over another method.

## Interface and compatibility limits

- **Training and new-row scores have different posterior meanings.**
  `scores_` contains the joint variational means estimated during fitting.
  `transform(new_data)` returns conditional score means under the fitted
  loading posterior, and `transform_posterior(new_data)` also returns the
  conditional covariance. Do not treat these conditional projections as the
  original joint training posterior.

- **`inverse_transform()` always returns dense output**, even when the input was sparse CSR/CSC.
  Use `predict_cells(rows, columns)` for chosen cells of the training table, or
  pass a block of score rows to `inverse_transform`.

- **`MissingAwareSparseOneHotEncoder` needs dense input for text categories**,
  because SciPy sparse matrices store only numbers. Its output is sparse, but
  `inverse_transform` then returns a dense object array.

- **Data convention.** `AutoEncoder` and the native `vbpca_py.VBPCA` estimator
  use samples × features. The explicit `vbpca_py.legacy.VBPCA` adapter and the
  low-level `pca_full` boundary retain features × samples.

- **Legacy RMS ordering with uncentered data.** The original MATLAB update
  order estimates the mean before updating the latent factors. With
  `bias=True` and non-zero feature means, this one-step lag can produce a
  period-2 RMS trace. It remains available as
  `bias_update_order="legacy"` and is selected automatically by
  `compat_mode="strict_legacy"`.

    Use `bias_update_order="post_factor"` to estimate the mean and evaluate
    RMS from the same factor state. `recommend_config()` and
    `compat_mode="modern"` select that order automatically. Pre-centering with
    `MissingAwareStandardScaler` remains a useful conditioning step, but it is
    no longer required solely to align the mean and RMS diagnostics.

- **Legacy variance ordering with `rotate2pca`.** The MATLAB order updates the
  ARD prior variances $V_a$ before each iteration's PCA rotation, so the
  loadings update can apply a component's prior variance to a different
  column, and the returned $V_a$ need not match the returned components. It
  remains the `compat_mode="strict_legacy"` default
  (`variance_update_order="legacy"`); `variance_update_order="post_rotation"`
  re-estimates the prior variances after the rotation. Changing update order can change the fit; retain an explicit mode when reproducing an older analysis.

- **Fits are non-reproducible unless seeded.** `VBPCA(random_state=None)` (the default) draws fresh entropy for parameter initialization and any auto-generated xprobe mask on every call to `fit()`, so repeated fits on the same data can converge to different results. Pass an `int` or `np.random.Generator` via `random_state` for reproducible runs. Initialization is not seeded implicitly.

## References

- [Ilin and Raiko (2010)](https://www.jmlr.org/papers/v11/ilin10a.html) develops PCA with missing values and the variational Bayesian approximation.
- [Rubin (1976), *Inference and missing data*](https://doi.org/10.1093/biomet/63.3.581) gives the missing-data ignorability conditions; VBPCApy does not check them automatically.
