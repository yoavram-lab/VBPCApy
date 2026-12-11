# VBPCApy

Fit a low-dimensional Gaussian factor model directly to incomplete tables,
then inspect reconstructions and approximate posterior uncertainty.
VBPCApy combines a scikit-learn estimator, missing-aware preprocessing,
component selection and dense or sparse observation storage.

## Install

```bash
pip install vbpca-py
```

Use the version selector to match your installed release. Development
examples can use features that are not yet released.

## Start with a missing observation

The native API uses samples on rows and features on columns. A NaN is an
unobserved cell, rather than a value to fill before fitting:

```python
import numpy as np
from vbpca_py import VBPCA

rng = np.random.default_rng(7)
x = rng.normal(size=(40, 2)) @ rng.normal(size=(2, 6))
x += rng.normal(scale=0.3, size=x.shape)
x[0, 1] = np.nan  # leave an observation out of the likelihood
model = VBPCA(n_components=2, maxiters=8, niter_broadprior=0, random_state=19)
scores = model.fit_transform(x)
missing_mean = model.reconstruction_[0, 1]
missing_variance = model.predictive_variance_[0, 1]
assert scores.shape == (40, 2)
assert np.isfinite(missing_mean) and missing_variance > 0
```

This eight-iteration fit demonstrates the interface, not convergence or
calibration. The [uncertainty tutorial](tutorials/posterior-uncertainty.md)
compares a longer fit with a refinement run, distinguishes signal variance
from observation noise and projects new rows with conditional latent covariance.

## When to use VBPCApy

The [tool comparison guide](getting-started/choosing-a-tool.md) includes PPCA,
general variational inference and mixed-data factor-analysis alternatives.

| Your task | Starting point | What to consider |
| --- | --- | --- |
| Linear dimension reduction on a complete numeric table | [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) | SVD-based PCA is a direct baseline; VBPCApy adds an explicit variational factor posterior. |
| Prediction with missing predictors | [scikit-learn imputation](https://scikit-learn.org/stable/modules/impute.html) and a supervised estimator | An imputer-plus-estimator Pipeline is a useful baseline. VBPCApy is an unsupervised factor model, not a universal replacement for imputation. |
| Low-rank reconstruction of an incomplete table with uncertainty summaries | [VBPCApy missing-data workflow](tutorials/missing-data-model-selection.md) | Fit the observed cells and inspect held-out prediction, numerical stability and assumptions. |
| A custom likelihood, nonlinear model or hierarchical posterior | A general probabilistic programming framework | VBPCApy's Gaussian factor model is fixed; it does not provide arbitrary likelihoods or general variational inference. |
| Integration of multiple omics views or sample groups | [MOFA](https://biofam.github.io/MOFA2/) | A specialized multi-view model addresses a different structure from a single encoded VBPCApy table. |

Probabilistic PCA is a statistical model class, rather than a competing
package: VBPCApy uses a Bayesian, variational treatment of a linear Gaussian
factor model. Read [the algorithm](concepts/algorithm.md) and
[assumptions and limitations](limitations.md) before interpreting uncertainty.
The comparison above describes scope; it is not a performance ranking.

## Find the capability you need

| Capability | Guide |
| --- | --- |
| Input axes, masks, dense and sparse observations | [Quick start](getting-started/quickstart.md), [data convention](concepts/data-convention.md), [sparse workflows](tutorials/sparse-data.md) |
| Missing-aware scaling and categorical encoding | [Mixed-data preprocessing](tutorials/preprocessing-mixed-data.md), [worked notebook](tutorials/mixed-missing-table.ipynb) |
| Pipeline, grid search, cloning and named outputs | [scikit-learn recipes](howto/sklearn-recipes.md) |
| Rank selection and validation targets | [Model selection](concepts/model-selection.md) |
| Posterior variance and new-row projections | [Uncertainty tutorial](tutorials/posterior-uncertainty.md), [estimator reference](api/vbpca.md) |
| Fit diagnostics, stopping and reproducibility | [Convergence](howto/convergence.md), [runtime](howto/runtime-tuning.md) |
| Full runnable sources and actual figures | [Example gallery](gallery/index.md) |
| Legacy workflows and changed defaults | [0.5 migration](api/migration-05.md), [compatibility modes](howto/compatibility-modes.md) |

For installation extras and source builds, see [installation](getting-started/installation.md).
For bugs and questions, use [GitHub issues](https://github.com/yoavram-lab/VBPCApy/issues)
with your version, input shape and a small reproducible example.
