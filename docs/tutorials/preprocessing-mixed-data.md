# Preprocessing Mixed Tabular Data

Real-world datasets often mix categorical and continuous columns, contain
missing values, and have skewed or outlier-heavy distributions. This tutorial
shows how to use VBPCApy's missing-aware preprocessing pipeline to handle all
of these before fitting VB-PCA.

## Create a mixed dataset

```python
import numpy as np

rng = np.random.default_rng(42)
n_samples = 300

# Continuous columns (samples × features)
age = rng.normal(40, 12, n_samples)
income = rng.lognormal(10.5, 0.8, n_samples)

# Categorical column (3 categories encoded as integers)
region = rng.choice([0, 1, 2], size=n_samples)

# Stack into a single array
X = np.column_stack([age, income, region]).astype(float)

# Sprinkle 10% missing values
missing = rng.random(X.shape) < 0.10
X[missing] = np.nan

print(f"Shape: {X.shape}  ({n_samples} samples × 3 features)")
print(f"Missing: {np.isnan(X).sum()} entries ({100 * np.isnan(X).mean():.1f}%)")
```

## Preflight diagnostics

Before encoding, run `check_data` to flag potential issues:

```python
from vbpca_py import check_data

report = check_data(X, column_names=["age", "income", "region"])

print(f"Passed: {report.passed}")
for w in report.warnings:
    print(f"  ⚠ {w}")
print(f"\nSuggested transforms: {report.suggested_pretransforms}")
```

`check_data` inspects each column for skewness, outliers (by MAD), near-zero
variance, and high missing fractions. The `DataReport` suggests per-column
transforms such as log or winsorization.

It also checks categorical encodings. Integer codes with a handful of levels
are flagged as possible ordinal variables, and data that arrive already one-hot
encoded are scanned for blocks of 0/1 columns that share missingness and sum to
one. Detected blocks are returned as `report.suggested_feature_groups`; pass
them to `CVConfig(feature_groups=...)` so cross-validation holds out whole
variables. Rare levels and binary variables coded as a single indicator are
flagged too.

Continuous features are checked for scale. VBPCA's default priors assume
roughly unit-scale data, and a feature with a much larger spread dominates the
leading components, so `check_data` warns when feature standard deviations
differ by more than a factor of ten or their median is far from one.
Standardize each feature (`MissingAwareStandardScaler`) before fitting.

`report.missingness` summarizes where values are missing: the overall and
per-row missing fractions, complete rows, the number of distinct missingness
patterns, and rows above `missing_fraction_warn`, which are also flagged.
With `check_data(..., mcar_test=True)`, each continuous feature is compared
between rows where another feature is missing and rows where it is observed
(Welch's t-test, Bonferroni-corrected). A flagged pair is evidence that the
data are not missing completely at random; no flag does not prove that they
are.

## Encode with AutoEncoder

`AutoEncoder` chooses a transformer for each column from its observed values:

- Text columns, and integer columns with ≤ `cardinality_threshold` unique
  values → one-hot encoded.
- Other numeric columns → scaled (standard or min-max).

Numbers that stand for categories but are stored as decimals, such as `1.0`,
need `column_types`. So do integer columns of an all-numeric table that also has a
decimal column, because NumPy stores the whole table as decimals. In an object
array, mark missing numbers with NaN or `pandas.NA`: `None` is a category of its
own, which makes the column categorical.

```python
from vbpca_py import AutoEncoder

auto = AutoEncoder(
    cardinality_threshold=10,
    continuous_scaler="standard",
)
Z = auto.fit_transform(X)

print(f"Encoded shape: {Z.shape}")
print(f"Feature names: {auto.feature_names_out_}")
print(f"Variable of each column: {auto.feature_groups_}")
```

`feature_groups_` maps every encoded column back to its input variable, and
`feature_kinds_` records whether each variable was treated as categorical or
continuous. Keep them: the indicators of one categorical variable belong
together, so held-out validation should mask whole variables rather than
single indicators.

Two-level variables are coded with a single indicator by default
(`binary="single"`, a reference-level drop). Pass `binary="both"` to give them
one indicator per level like every other categorical variable.

Two further options change how the indicators enter the model:

- `drop="first"` drops each variable's first level (the first entry of its
  `categories_`). A complete one-hot block sums to one, so its indicators are
  linearly dependent; dropping a level removes that dependence.
- `block_weighting="equal_variance"` scales each variable's block so its total
  variance on the fitting data is one. Without it, a variable with many levels
  contributes more variance than a binary one and can dominate the leading
  components; with it, every variable contributes equally, in the spirit of
  multiple correspondence analysis.

`inverse_transform` undoes both, so reconstructions decode back to levels.

Ordered categories (a three-point scale, a frequency rating) can instead enter
as one numeric column. List them as `"ordinal"` in `column_types`: their levels
map to equally spaced scores in sorted order (or the order you pass to
`MissingAwareOrdinalEncoder(levels=...)`), scaled with `continuous_scaler`.
Ordinal columns are never inferred, because the data cannot say whether levels
are ordered.

```python
ordinal_auto = AutoEncoder(
    column_types=["ordinal", "categorical", "continuous"]
)
```

## Fit VB-PCA

`AutoEncoder` and `VBPCA` both use samples × features, so the encoded table is
passed to the estimator directly. Missing entries stay `NaN` after encoding,
and the estimator treats them as unobserved.

```python
from vbpca_py import VBPCA

model = VBPCA(n_components=3, maxiters=200, record_cost=True, random_state=0)
model.fit(Z)

print(f"Training RMS: {model.rms_:.4f}")
print(f"Cost: {model.cost_:.2f}")
```

## Round-trip reconstruction

The model reconstructs every encoded entry, including the missing ones.
`AutoEncoder.inverse_transform` maps that reconstruction back to the original
variables:

```python
X_recon = auto.inverse_transform(model.reconstruction_)

print(f"Reconstructed shape: {X_recon.shape}")
```

The `inverse_transform` of `AutoEncoder` decodes one-hot columns back to
integer categories and inverts the scaling on continuous columns.

## Individual preprocessors

You can also use the individual transformers directly for finer control:

```python
from vbpca_py import (
    MissingAwareStandardScaler,
    MissingAwareOneHotEncoder,
    MissingAwareLogTransformer,
    MissingAwarePowerTransformer,
    MissingAwareWinsorizer,
)

# Log-transform a skewed column
log_tf = MissingAwareLogTransformer()
income_log = log_tf.fit_transform(income.reshape(-1, 1))

# Winsorize outliers to 1st–99th percentile
winsor = MissingAwareWinsorizer(lower_quantile=0.01, upper_quantile=0.99)
income_clipped = winsor.fit_transform(income.reshape(-1, 1))

# Yeo-Johnson power transform
power = MissingAwarePowerTransformer()
income_power = power.fit_transform(income.reshape(-1, 1))
```

These transformers preserve NaN entries through the round-trip and support
`inverse_transform` for reconstruction (except `MissingAwareWinsorizer`, which
is lossy).

## Parts of a whole

Proportions, concentrations and relative abundances carry information only in the ratios
between parts. Analyse them as log-ratios:

```python
import numpy as np

from vbpca_py import MissingAwareLogRatioTransformer

shares = np.array([[0.20, 0.30, 0.50], [0.40, 0.40, 0.20], [0.25, 0.60, np.nan]])
ratios = MissingAwareLogRatioTransformer(method="ilr", missing="propagate")
coordinates = ratios.fit_transform(shares)  # shape (3, 2)
```

A missing part needs a decision, so the default refuses it:

| `missing` | `"clr"`, one value for each part | `"ilr"`, one coordinate fewer |
| --- | --- | --- |
| `"error"` (default) | Refused | Refused |
| `"propagate"` | The complete row becomes missing | Only coordinates that use the part become missing |
| `"observed"` | Ratios to the geometric mean of the observed parts | Not available |

In the example, the last row keeps its first coordinate, which compares the first two
parts. Put parts that are often missing in the last columns, so that more coordinates stay
observed.

`"observed"` keeps all observed cells, but the reference then differs between rows: a row
without its largest part is shifted against the same row with all parts. A principal
component can show this shift instead of a real difference.

Zeros are refused too, because their log-ratios are infinite. Set `zero_replacement` to a
value such as half the detection limit, and compare the results for several values.

## Next steps

- [Sparse Data Workflows](sparse-data.md) — work with sparse matrices.
- [Preprocessing API reference](../api/preprocessing.md) — full documentation for
  all transformers.
