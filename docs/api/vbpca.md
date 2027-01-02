# VBPCA

The native estimator accepts samples by features. Fitted arrays and their
optional diagnostics are documented under Attributes below. A completed fit
and its stopping reason do not establish statistical calibration.

::: vbpca_py.VBPCA
    options:
      inherited_members:
        - inverse_transform
        - predict_cells
        - predict_new_cells
        - get_covariance
        - get_precision
        - score_samples
        - score
        - effective_rank

For reconstruction and observation variances, descriptive held-out interval
coverage and new-row latent covariance, see the
[uncertainty tutorial](../tutorials/posterior-uncertainty.md).

## Factorial posterior for many components

::: vbpca_py.FactorialVBPCA
    options:
      inherited_members:
        - inverse_transform
        - predict_cells
        - predict_new_cells
        - get_covariance
        - get_precision
        - score_samples
        - score
        - effective_rank

See [Factorial posterior](../concepts/algorithm.md#factorial-posterior-vbpcad)
for the model and for how it differs from `VBPCA`.

`FactorialVBPCA.transform_posterior` returns conditional means and full latent
covariances for new rows, in the same `ProjectionPosterior` format as `VBPCA`.
These covariances differ from its diagonal training variances. Both methods
include the fitted loading second moments in the conditional precision; they
do not integrate the exact joint posterior over loadings and scores.

After a factorial fit, `settings_` is a versioned JSON-compatible snapshot of
its resolved parameters, initial random-generator state, internal data scale and
termination details. `data_scale_` is the observed RMS divisor and
`convergence_reason_` is `"objective"` or `"maxiters"`. The recorded thread
policy distinguishes an explicit request from automatic per-sweep choices;
actual worker counts are not measured. This record is not a checkpoint or a
replacement for retaining input data and software/dependency versions.

## Conditional projection records

::: vbpca_py.ProjectionPosterior

## Explicit legacy interface

`vbpca_py.legacy.VBPCA` accepts features by samples. Its `components_` has
shape (features, components), `scores_` has shape (components, samples), and
`mean_` has shape (features, 1). Optional reconstruction and variance arrays
also use features by samples. Its `transform` returns training scores, rather
than native conditional projections of new rows. See the
[0.5 migration guide](migration-05.md) before reusing historical callers.

::: vbpca_py.legacy.VBPCA

## Low-level solver

::: vbpca_py.legacy.pca_full
