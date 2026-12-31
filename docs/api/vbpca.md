# VBPCA

The native estimator accepts samples by features. Fitted arrays and their
optional diagnostics are documented under Attributes below. A completed fit
and its stopping reason do not establish statistical calibration.

::: vbpca_py.VBPCA

For reconstruction and observation variances, descriptive held-out interval
coverage and new-row latent covariance, see the
[uncertainty tutorial](../tutorials/posterior-uncertainty.md).

## Factorial posterior for many components

::: vbpca_py.FactorialVBPCA

See [Factorial posterior](../concepts/algorithm.md#factorial-posterior-vbpcad)
for the model and for how it differs from `VBPCA`.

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
