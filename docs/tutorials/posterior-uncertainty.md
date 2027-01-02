# Uncertainty for missing cells and new rows

For selected cells of new rows, both native estimators provide
`predict_new_cells(X_new, rows, columns, return_variance=True)`. It returns
approximate signal means and variances; `variance_kind="observation"` adds the
fitted observation-noise variance. It conditions on the observed input cells,
so hide a target cell and its encoded variable block before validating it.
Chosen training cells instead use `predict_cells`, whose score posterior was
estimated jointly during fitting. These two operations can give different
answers on the same numerical table.

The output arrays preserve request order and duplicates. Only requested rows
are projected, in bounded blocks; a full reconstruction or all-row latent
covariance bank is not materialized. `max_dense_bytes` counts the combined
returned mean/variance arrays, rather than peak process memory.

```python
import numpy as np
from vbpca_py import VBPCA, FactorialVBPCA

training = np.random.default_rng(9).normal(size=(20, 5))
new_rows = np.array([[0.0, np.nan, 0.5, -0.2, 1.0]])
for estimator in (VBPCA, FactorialVBPCA):
    fitted = estimator(
        2, maxiters=4, niter_broadprior=0, random_state=3, num_cpu=1
    ).fit(training)
    means, variances = fitted.predict_new_cells(
        new_rows, [0], [1], return_variance=True, variance_kind="observation"
    )
    assert means.shape == variances.shape == (1,)
```

This small capped fit demonstrates the interface; fit quality needs a separate
convergence assessment.

VBPCApy returns uncertainty about the reconstructed signal separately from
uncertainty about a noisy observation. This example uses the existing public
fit diagnostics and conditional projection record to show that distinction.
It generates an 80-row, six-feature table from two latent factors plus Gaussian
noise with standard deviation 0.3 in input units. One randomly chosen cell per
row is withheld. The generating signal and withheld observations are used only
for assessment; fitting sees NaNs at those cells.

## Fit and check the numerical endpoint

The example fixes the capacity at two for this known-generating-model exercise.
It does not select capacity using withheld answers. A training-RMS plateau
with a 100-iteration window and absolute/relative tolerance 1e-8 controls
stopping, after a 50-iteration broad-prior phase, with a cap of 2,000 iterations.
The returned fit must report numerical convergence. A second fit uses the same
initialization and prior settings, disables stopping and runs 4,000 iterations.
The example retains both endpoints and refuses to display a successful tutorial
if either the reconstruction or predictive-variance relative norm changes by
more than 1%. This is a numerical comparison for this table, not a general
posterior-accuracy or convergence guarantee. See
[convergence tuning](../howto/convergence.md) for the limitations of stopping rules.

```bash
python scripts/gallery_uncertainty.py --output-dir results/uncertainty
```

The [executed gallery](../gallery/uncertainty/index.md) contains the complete
source, actual stopping reason/iterations, larger-cap changes, coverage counts
and downloaded native arrays from that execution. The documentation build runs
the script rather than using a saved figure from a previous fit.

## Separate signal and observation uncertainty

For each training-table cell, `reconstruction_` is the joint variational
reconstruction mean and `variance_` is its reconstruction variance.
`predictive_variance_` adds the fitted observation-noise variance:

```text
np.testing.assert_allclose(
    model.predictive_variance_, model.variance_ + model.noise_variance_
)
```

Here `model` is the fitted estimator in the complete script. These attributes
use samples by features, including cells withheld from training. They require
`return_diagnostics=True`, the default. Missing-value uncertainty is not a
second imputation fit: the arrays come from the same fitted variational model.

Let `z` be the standard Normal 0.975 quantile. The script displays
`reconstruction_ ± z * sqrt(variance_)` for the generating signal and
`reconstruction_ ± z * sqrt(predictive_variance_)` for noisy observations.
These are **pointwise, Normal-approximation intervals from variational moments**.
Products of uncertain factors need not be Normal, and this variational
approximation does not integrate all parameter uncertainty exactly. A nominal
95% interval is not a calibration guarantee or a simultaneous band over cells.

![Intervals and withheld values from the executed example](../gallery/uncertainty/uncertainty.png)

Observation intervals are wider because they add fitted observation noise.
The plot shows the first 16 withheld cells in row order, chosen without looking
at their errors. Blue dots and short intervals describe reconstructed signal;
gray intervals describe noisy observations. Crosses mark actual withheld
observations and plus signs mark their generating noiseless signal, all in
input units. The title reports counts across **all 80** withheld cells, not
only the 16 displayed. Both coverage counts are retained regardless of how they
compare with the nominal 95% level. They are descriptive for this one table;
shared fitted factors and within-table dependence do not provide 80 independent
replications of a calibration study.

## Project independent new rows

The script generates three separate new rows, makes one entry of the first
row missing and all entries of the third row missing, then calls:

```text
posterior = model.transform_posterior(new_values)
```

`posterior.mean` has shape `(3, 2)` and `posterior.covariance` has shape
`(3, 2, 2)`. The record contains conditional latent-score means and full
covariance matrices under the fixed fitted state. Its arrays are fresh and
writable; it does not refit the model. The wholly missing row returns zero
latent mean and the two-dimensional identity prior covariance. This describes
latent scores, not a new-row observation interval; do not substitute that
covariance directly for `predictive_variance_` in feature coordinates.

Finally, the script compares `model.scores_` with `model.transform(training)`.
The former contains jointly fitted training means; the latter recomputes
conditional means under the fixed fitted parameters. They can differ, so a
projection of the training table is not a round-trip identity. The actual
maximum difference is retained alongside the numerical and coverage results.

## Complete executed source

The two excerpts above use variables from this complete script. Run the command
at the start of the tutorial to generate its inputs, retained fit records,
summary and figure. Failed gallery builds retain their staged source, outputs
and process logs under `results/gallery-failures/`; CI uploads those records.

??? example "Complete standalone script"
    ```python
    --8<-- "scripts/gallery_uncertainty.py"
    ```
