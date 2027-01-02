# VBPCApy

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://yoavram-lab.github.io/VBPCApy/)
[![DOI](https://zenodo.org/badge/877331914.svg)](https://doi.org/10.5281/zenodo.19389250)

VBPCApy fits a low-dimensional Gaussian factor model to incomplete tables.
Missing entries are omitted from the observation likelihood; they do not need
an imputed value before fitting. The package returns reconstructions and
approximate posterior variances, with a scikit-learn estimator and
missing-aware preprocessing for numerical and encoded categorical variables.

Use it for exploratory latent-factor analysis and reconstruction when a linear
Gaussian model is appropriate. Native missing-value handling does not model the
missingness mechanism or guarantee calibrated uncertainty. See
[when to use VBPCApy](https://yoavram-lab.github.io/VBPCApy/dev/#when-to-use-vbpcapy)
and [assumptions and limitations](https://yoavram-lab.github.io/VBPCApy/dev/limitations/).

## Install and try it

```bash
pip install vbpca-py
```

The native estimator uses **samples × features**. This small example leaves a
value missing and reads its reconstruction and predictive variance:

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

Eight iterations demonstrate the API; they do not establish convergence.
`predictive_variance_` includes observation noise. See the
[executed uncertainty tutorial](https://yoavram-lab.github.io/VBPCApy/dev/tutorials/posterior-uncertainty/)
for a longer fit, a refinement comparison and the limits of interval interpretation.

The same missing-valued table can enter a scikit-learn Pipeline:

```python
from sklearn.pipeline import make_pipeline
from vbpca_py import MissingAwareStandardScaler

pipeline = make_pipeline(
    MissingAwareStandardScaler(),
    VBPCA(n_components=2, maxiters=8, niter_broadprior=0, random_state=19),
)
assert pipeline.fit_transform(x).shape == (40, 2)
```

Scaling is learned during `fit`; row-wise cross-validation refits it within
training folds. These short fits still serve only as interface examples.

## Learn the workflow

Use `predict_cells` for chosen cells of the training posterior and
`predict_new_cells` for chosen cells of new rows. The latter can return signal
or observation variance without forming a full reconstructed table. Withhold
the target cells from its input when evaluating predictive accuracy.

Both native estimators provide `transform_posterior` for conditional score
means and covariances of new rows. `FactorialVBPCA.settings_` also records its
resolved fit settings, internal scale and stopping reason for JSON export.

- [Quick start](https://yoavram-lab.github.io/VBPCApy/dev/getting-started/quickstart/): dense and sparse observations, masks and outputs.
- [Preprocessing mixed tables](https://yoavram-lab.github.io/VBPCApy/dev/tutorials/preprocessing-mixed-data/): encoding, scaling and reconstruction.
- [scikit-learn recipes](https://yoavram-lab.github.io/VBPCApy/dev/howto/sklearn-recipes/): Pipeline, ColumnTransformer, grid search, row validation and output names.
- [Component selection](https://yoavram-lab.github.io/VBPCApy/dev/concepts/model-selection/): distinguish new-row validation from held-out cells; fit preprocessing within raw-table folds.
- [Executed gallery](https://yoavram-lab.github.io/VBPCApy/dev/gallery/): complete sources, actual outputs and figures.
- [API reference](https://yoavram-lab.github.io/VBPCApy/dev/api/vbpca/): fitted attributes, shapes and public methods.

This README and its guide links describe development source. Use the
documentation version selector for your installed release; development pages
may describe unreleased changes. The explicit `vbpca_py.legacy.VBPCA`
adapter retains the feature-first interface and historical defaults. Consult the
[0.5 migration guide](https://yoavram-lab.github.io/VBPCApy/dev/api/migration-05/)
before changing an established workflow.

The existing feature-first missing-data demonstration can also save a comparison
of generated and reconstructed values for observed and held-out cells:

```bash
just example-missing results/missing-pca
# Or: uv run --extra plot python scripts/example_missing_pca.py --save results/missing-pca
```

This writes four files, replacing the same filenames if present:

| File | Displayed quantity |
| --- | --- |
| `reconstruction.png` | Generated values (including noise) versus reconstruction, with separate observed/held-out cells. |
| `scree.png` | Explained-variance ratios and their cumulative sum from the final fitted model. |
| `variance_explained.png` | Absolute explained variance from the existing plotting helper and final fitted model. |
| `selection_trace.png` | Training RMS at each actually evaluated candidate rank, with the selected rank marked. |

The trace describes candidate fits; the other plots use the subsequent final
fit. Only evaluated ranks are shown: patience or the trial cap can stop the
requested sweep early. Training RMS is not independent predictive validation.
The existing unseeded fitting defaults mean separate runs need not select the
same rank. Without `--save`, the script prints its existing summaries and does
not import Matplotlib.
It retains the legacy orientation, training-RMS component selection and fitting
defaults. One synthetic reconstruction does not establish convergence, predictive
accuracy or uncertainty calibration; use the tutorials above for validation
workflows.

## Support and contribute

Report a reproducible example, package version and input shape in
[GitHub issues](https://github.com/yoavram-lab/VBPCApy/issues).
Documentation examples and focused bug reports are welcome; see
[contributing](https://github.com/yoavram-lab/VBPCApy/blob/main/CONTRIBUTING.md).
For a local documentation build, install the `docs` and `plot` extras and run
`just docs-check`. Development and numerical validation details are in the
[documentation](https://yoavram-lab.github.io/VBPCApy/dev/howto/numerical-validation/).

## Citation and license

The current released software citation is:

```bibtex
@software{vbpca_py2026,
  author = {Macdonald, Joshua and Naim, Shany and Ram, Yoav},
  title = {{VBPCApy}: Variational Bayesian PCA with Missing Data Support},
  year = {2027},
  url = {https://github.com/yoavram-lab/VBPCApy},
  version = {0.7.0},
  doi = {10.5281/zenodo.19389250},
}
```


VBPCApy implements the variational Bayesian PCA approach of
[Ilin and Raiko (2010)](https://www.jmlr.org/papers/v11/ilin10a.html).
Please cite both the algorithm and the version of the software used;
[CITATION.cff](https://github.com/yoavram-lab/VBPCApy/blob/main/CITATION.cff)
and the [citation page](https://yoavram-lab.github.io/VBPCApy/dev/citation/)
provide the records. VBPCApy is distributed under the
[MIT license](https://github.com/yoavram-lab/VBPCApy/blob/main/LICENSE).
