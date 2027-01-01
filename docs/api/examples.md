# Executed public API examples

These small examples illustrate input and output contracts. Their short fits
are not convergence, rank-recovery or calibration evidence. The documentation
check executes every block and checks coverage against the root export list.
Typing aliases are imported from `vbpca_py.results`.

## Fit and conditional projection

```python
# API: VBPCA PCAOptions ProjectionPosterior
import numpy as np
from vbpca_py import VBPCA, PCAOptions, ProjectionPosterior

x = np.random.default_rng(8).normal(size=(12, 3))
x[0, 0] = np.nan
options = dict(maxiters=2, niter_broadprior=0, random_state=8,
               num_cpu=1, runtime_tuning="off", verbose=0)
configuration = PCAOptions(maxiters=2)
model = VBPCA(1, **options).fit(x)
projection = model.transform_posterior(x[:2])
assert isinstance(projection, ProjectionPosterior)
assert projection.mean.shape == (2, 1)
assert projection.covariance.shape == (2, 1, 1)
assert configuration.maxiters == 2
```

## Starting values and the order of stopping criteria

```python
# API: StartingValues DEFAULT_CRITERION_ORDER
from vbpca_py import DEFAULT_CRITERION_ORDER, StartingValues

start = VBPCA(1, **options).starting_values(x)
assert isinstance(start, StartingValues)
repeated = VBPCA(1, init=start, **options).fit(x)
assert np.array_equal(repeated.components_, model.components_)
assert repeated.settings_["criterion_order"] == list(DEFAULT_CRITERION_ORDER)
```

## Factorial posterior and selected cells

`predict_cells` reconstructs only the requested training cells. `VBPCA` has the
same method.

```python
# API: FactorialVBPCA
from vbpca_py import FactorialVBPCA

factorial = FactorialVBPCA(1, maxiters=30, random_state=8).fit(x)
cells, cell_variance = factorial.predict_cells([0, 4], [0, 2], return_variance=True)
assert cells.shape == cell_variance.shape == (2,)
assert factorial.transform(x[:2]).shape == (2, 1)
```

## Preprocessing numeric observations

Each transformer fits its state on the training table. Missing entries stay
missing; a leading masker can exclude placeholders before a Pipeline.

```python
# API: ObservationMasker MissingAwareStandardScaler MissingAwareMinMaxScaler MissingAwareLogTransformer MissingAwarePowerTransformer MissingAwareWinsorizer
from vbpca_py import (
    ObservationMasker, MissingAwareStandardScaler, MissingAwareMinMaxScaler,
    MissingAwareLogTransformer, MissingAwarePowerTransformer,
    MissingAwareWinsorizer,
)

numeric = np.array([[1., 2.], [2., np.nan], [4., 6.], [8., 9.]])
observed = ~np.isnan(numeric)
masked = ObservationMasker().fit_transform(numeric, mask=observed)
assert np.isnan(masked[1, 1])
for transformer in (
    MissingAwareStandardScaler(), MissingAwareMinMaxScaler(),
    MissingAwareLogTransformer(), MissingAwarePowerTransformer(),
    MissingAwareWinsorizer(),
):
    transformed = transformer.fit_transform(numeric)
    assert transformed.shape == numeric.shape
    assert np.isnan(transformed[1, 1])
```

## Compositions

Log-ratios keep the information in the parts of a whole. Here a coordinate becomes missing
only if it uses a missing part.

```python
# API: MissingAwareLogRatioTransformer
from vbpca_py import MissingAwareLogRatioTransformer

shares = np.array([[0.2, 0.3, 0.5], [0.4, 0.4, 0.2], [0.25, 0.6, np.nan]])
ratios = MissingAwareLogRatioTransformer(method="ilr", missing="propagate")
coordinates = ratios.fit_transform(shares)
assert np.isnan(coordinates).tolist() == [[False, False], [False, False], [False, True]]
assert np.allclose(ratios.inverse_transform(coordinates)[:2], shares[:2])
```

## Categorical and mixed tables

The encoders accept labels. The sparse one-hot encoder needs dense input for
text, returns sparse indicators and represents missing observations by absent entries.

```python
# API: MissingAwareOneHotEncoder MissingAwareOrdinalEncoder MissingAwareSparseOneHotEncoder AutoEncoder EncodedVariable EncodingSchema
from vbpca_py import (
    MissingAwareOneHotEncoder, MissingAwareOrdinalEncoder,
    MissingAwareSparseOneHotEncoder, AutoEncoder, EncodedVariable, EncodingSchema,
)

labels = np.array([["low"], ["high"], [np.nan], ["low"]], dtype=object)
one_hot = MissingAwareOneHotEncoder().fit(labels)
encoded = one_hot.transform(labels)
assert encoded.shape[0] == 4
ordinal = MissingAwareOrdinalEncoder(levels=[["low", "high"]]).fit(labels)
assert np.isnan(ordinal.transform(labels)[2, 0])
sparse_encoder = MissingAwareSparseOneHotEncoder().fit(
    np.array([[0.], [1.], [np.nan], [0.]])
)
assert sparse_encoder.transform(np.array([[0.], [1.]])).shape[0] == 2
mixed = np.array([["low", 1.], ["high", 2.], ["low", 4.]], dtype=object)
encoder = AutoEncoder(column_types=["categorical", "continuous"]).fit(mixed)
schema = encoder.encoding_schema_
assert isinstance(schema, EncodingSchema)
assert all(isinstance(variable, EncodedVariable) for variable in schema.variables)
schema.validate(encoder.transform(mixed).shape[1], strict_numeric=True)
```

## Screen data and inspect recommendations

A data report supplies descriptive warnings; it does not certify model
adequacy. Configuration recommendations retain their documented validation
scope and do not guarantee recovery on new data.

```python
# API: check_data DataReport recommend_config
from vbpca_py import check_data, DataReport, recommend_config

report = check_data(x)
assert isinstance(report, DataReport)
assert isinstance(report.warnings, list)
recommended = recommend_config(n=200, p=100)
assert isinstance(recommended, dict)
```

## Holdouts and capacity selection

Cellwise held-out error differs from the estimator's new-row plug-in log score.
The zero-component candidate models offsets and noise without latent factors.

```python
# API: make_xprobe_mask select_n_components SelectionConfig cross_validate_components CVConfig RANK_ZERO_SELECTION_SUPPORTED
from vbpca_py import (
    make_xprobe_mask, select_n_components, SelectionConfig,
    cross_validate_components, CVConfig, RANK_ZERO_SELECTION_SUPPORTED,
)

training, probe = make_xprobe_mask(
    x, .2, rng=np.random.default_rng(8), preserve_training_support=True
)
assert training.shape == x.shape
assert np.count_nonzero(~np.isnan(probe)) > 0
selected, metrics, trace, selected_model = select_n_components(
    x, components=[0, 1], config=SelectionConfig(metric="prms"),
    xprobe_fraction=.2, preserve_training_support=True, **options
)
assert selected in (0, 1) and len(trace) == 2
cv_config = CVConfig(n_splits=2, seed=8)
cv_selected, cv_trace = cross_validate_components(
    x, components=[0, 1], config=cv_config, **options
)
assert RANK_ZERO_SELECTION_SUPPORTED
assert cv_selected in (0, 1) and len(cv_trace) == 2
```

## Fit preprocessing within raw-variable folds

A fresh encoder is fitted on each training fold. Continuous-only input keeps
this example small; nominal vocabularies and unknown-level handling require
separate choices for mixed tables.

```python
# API: prepare_raw_cv_folds PreprocessedFold cross_validate_raw_components
from vbpca_py import (
    prepare_raw_cv_folds, PreprocessedFold, cross_validate_raw_components,
)

def encoder_factory():
    return AutoEncoder(column_types=["continuous"] * 3, handle_unknown="raise")

folds = prepare_raw_cv_folds(x, encoder_factory=encoder_factory, config=cv_config)
assert len(folds) == 2 and all(isinstance(fold, PreprocessedFold) for fold in folds)
raw_selected, raw_trace, fitted_folds = cross_validate_raw_components(
    x, encoder_factory=encoder_factory, components=[0, 1],
    config=cv_config, **options
)
assert raw_selected in (0, 1) and len(fitted_folds) == 2
```

## Low-level result dictionaries and typing names

`pca_full` takes **features by samples**. These annotations describe ordinary
arrays and dictionaries; they do not add shape checks or copy their contents.
Typing aliases are only in the result module.

```python
# API: PCAResult LearningCurve CovarianceResult HyperparameterResult PosteriorCovariances
from vbpca_py.legacy import pca_full
from vbpca_py.results import (
    PCAResult, LearningCurve, CovarianceResult, HyperparameterResult,
    Float64Array, IndexArray, NumericTraceKey, PhaseTimingKey, PosteriorCovariances,
)

result: PCAResult = pca_full(x.T, n_components=1, **options)
curve: LearningCurve = result["lc"]
loadings: Float64Array = result["A"]
indices: IndexArray = np.arange(loadings.shape[0], dtype=np.int_)
metric: NumericTraceKey = "rms"
phase: PhaseTimingKey = "phase_total_sec"
covariances: PosteriorCovariances = result["Av"]
covariance_record: CovarianceResult = result["cv"]
hyperparameters: HyperparameterResult = result["hp"]
assert loadings.shape == (3, 1) and indices.shape == (3,)
assert metric in curve
```
