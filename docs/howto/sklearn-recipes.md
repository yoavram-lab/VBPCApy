# scikit-learn recipes

These recipes use the samples-by-features 0.5 API. Run the common setup first,
then any recipe that uses its variables. They demonstrate composition with
existing sklearn tools; the short fitting budget does not establish convergence
or compare statistical methods. Install the `data` extra for the pandas recipe.

```python
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from vbpca_py import VBPCA, MissingAwareStandardScaler

rng = np.random.default_rng(23)
x = rng.normal(size=(36, 3))
x[rng.random(x.shape) < .1] = np.nan
# A manufactured label is used only to demonstrate the classifier interface.
y = (np.nan_to_num(x[:, 0]) > 0).astype(int)
fit_options = dict(maxiters=8, niter_broadprior=0, random_state=23,
                   num_cpu=1, runtime_tuning="off", verbose=0)
```

## Extract features before a supervised estimator

Fit preprocessing and latent factors **inside** the Pipeline so row validation
learns both from training rows only. The classifier receives finite conditional
latent means. No separate imputer is needed for this example's missing entries.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

classifier = Pipeline([
    ("scale", MissingAwareStandardScaler()),
    ("features", VBPCA(1, **fit_options)),
    ("classify", LogisticRegression()),
])
accuracy = cross_val_score(classifier, x, y, cv=3, error_score="raise")
assert accuracy.shape == (3,) and np.isfinite(accuracy).all()
```

The supervised score is classification accuracy here. It is distinct from
VBPCA's own unsupervised row log score and from held-out-cell reconstruction
error. These manufactured labels supply no application accuracy claim.

## Select columns before latent-factor fitting

`ColumnTransformer` can assign different preprocessing to declared columns.
Keep missing values in the transformed table for VBPCA to handle; do not send
original-width masks through a width-changing transformer.

```python
from sklearn.compose import ColumnTransformer
from vbpca_py import MissingAwareMinMaxScaler

columns = ColumnTransformer([
    ("standard", MissingAwareStandardScaler(), [0, 1]),
    ("range", MissingAwareMinMaxScaler(), [2]),
])
column_pipeline = Pipeline([
    ("columns", columns), ("model", VBPCA(1, **fit_options)),
])
projected = column_pipeline.fit_transform(x)
assert projected.shape == (36, 1) and np.isfinite(projected).all()
```

## Search capacity using held-out rows

With no `scoring=` override, `GridSearchCV` uses the Pipeline's final
estimator's `score`: Gaussian marginal log density of each row's observed
subvector, averaged over rows, integrating latent scores under fixed loading
means and noise. Larger values are preferred. This is in the Pipeline's
transformed feature coordinates; it is not an average over observed cells or
a density in original units with a scaler Jacobian. This does not integrate
loading posterior uncertainty.

```python
from sklearn.model_selection import GridSearchCV, KFold

unsupervised = Pipeline([
    ("scale", MissingAwareStandardScaler()),
    ("model", VBPCA(1, **fit_options)),
])
splitter = KFold(n_splits=3, shuffle=True, random_state=23)
search = GridSearchCV(
    unsupervised, {"model__n_components": [0, 1]},
    cv=splitter, error_score="raise",
).fit(x)
assert search.best_params_["model__n_components"] in (0, 1)
assert np.isfinite(search.cv_results_["mean_test_score"]).all()
```

## Clone and inspect parameters

A clone copies requested configuration, without carrying fitted state.
Pipeline parameter names include the step name followed by two underscores.

```python
requested = clone(search.best_estimator_)
requested.set_params(model__n_components=2)
assert requested.get_params()["model__n_components"] == 2
assert not hasattr(requested.named_steps["model"], "components_")
```

## Preserve names and pandas output

```python
import pandas as pd

frame = pd.DataFrame(x, columns=["length", "mass", "rate"])
named = clone(unsupervised).set_output(transform="pandas")
scores = named.fit_transform(frame)
assert scores.columns.tolist() == named.get_feature_names_out().tolist()
assert scores.index.equals(frame.index)
```

This output contains latent features (`vbpca0` for one component), not
reconstructed input variables. Inverse transforms and `transform_posterior`
retain their documented array/record outputs.

## Read the model covariance

`get_covariance()` and `get_precision()` return the feature covariance of the
fitted model and its inverse, as scikit-learn's `PCA` does:

```python
model = VBPCA(n_components=2, **fit_options).fit(x)
covariance = model.get_covariance()
precision = model.get_precision()
print(np.allclose(covariance @ precision, np.eye(x.shape[1])))
```

They use the loading means and the noise variance, like `score_samples`, and
leave out the uncertainty of the loadings. Both are dense
features x features arrays; `max_dense_bytes` limits their size.

## Route observation masks before preprocessing

A leading `ObservationMasker` consumes masks in original-feature coordinates.
Its Pipeline alias is `observation_mask`; direct calls use `mask`. Enable
sklearn metadata routing so cross-validation can slice masks with the rows.

```python
from sklearn import config_context
from vbpca_py import ObservationMasker

mask = ~np.isnan(x)
mask[0, 0] = False
placeholders = np.where(mask, x, -999.)
masked_pipeline = Pipeline([
    ("observe", ObservationMasker()),
    ("scale", MissingAwareStandardScaler()),
    ("model", VBPCA(1, **fit_options)),
])
with config_context(enable_metadata_routing=True):
    masked_search = GridSearchCV(
        masked_pipeline, {"model__n_components": [0, 1]},
        cv=splitter, error_score="raise",
    ).fit(placeholders, observation_mask=mask)
    new_scores = masked_search.best_estimator_.transform(
        placeholders[:2], observation_mask=mask[:2]
    )
assert new_scores.shape[0] == 2 and np.isfinite(new_scores).all()
```

Use the selected Pipeline's `transform`, as shown: the search wrapper's
`transform` does not accept this mask metadata. Leave `transform_input` unset;
raw masks must not be transformed as though they were feature values.

## Choose rows or cells for validation

| Question | Interface | What is withheld |
| --- | --- | --- |
| Can a fitted workflow score or predict new samples? | sklearn row CV / `GridSearchCV` | Complete rows; preprocessing is fitted within each training split. |
| Can factors reconstruct missing cells of the same samples? | `cross_validate_components` | Observed encoded cells, or declared feature groups; supplied preprocessing is already fitted. |
| Can the full preprocessing-and-factor workflow reconstruct original variables? | `cross_validate_raw_components` | Original-variable cells; each fold fits its own encoder on training observations. |

Do not interpret a row score as a cellwise PRMS or use a whole-table fitted
encoder to claim preprocessing-independent cell validation. See the
[executed API examples](../api/examples.md#fit-preprocessing-within-raw-variable-folds)
for the two cellwise APIs, and the
[complete mixed-table workflow](../tutorials/missing-aware-pipeline.md) for
masked categories, reconstruction and original-unit output.
