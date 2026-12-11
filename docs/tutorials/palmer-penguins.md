# A public table with natural missing values

This tutorial uses all 344 rows of the simplified Palmer penguins table to
illustrate mixed-data preprocessing and missing-value reconstruction. It is a
software teaching example, with no new biological interpretation. The
[executed example](../gallery/penguins/index.md) provides the complete source,
actual output, figures, native arrays and the exact CSV used by the run.

The data are distributed under CC0 by the
[palmerpenguins project](https://allisonhorst.github.io/palmerpenguins/).
Credit Allison Horst, Alison Hill and Kristen Gorman for the package
([2020 archive](https://doi.org/10.5281/zenodo.3960218)), and Kristen Gorman and
the Palmer Station LTER programme for the underlying data; see
[Gorman et al. (2014)](https://doi.org/10.1371/journal.pone.0090081).
The bundled CSV comes from upstream commit
`8957207b78d6ccd1b4654a9dd9c9041b657478ab`; its SHA-256 is
`f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93`.
The script verifies these bytes before fitting. No upstream artwork is reused.

## Define the training and assessment observations

Four numerical variables describe bill length and depth (mm), flipper length
(mm) and body mass (g). Species, island and sex are categorical. Year remains
in the source CSV but is not fitted. The four numerical variables each have
two naturally missing entries; sex has eleven. Their unknown values are not
assessment truth.

Before preprocessing or capacity selection, the script withholds 80 observed
numerical cells using seed 934. These artificial assessment cells are excluded
from every training step. All rows remain, including two rows that the data
report flags as having more than half their encoded values missing. No
missingness mechanism is established by this report or by the withheld-cell
experiment. In particular, artificial withholding does not validate recovery
of naturally missing values.

## Fit preprocessing within each validation fold

`AutoEncoder` standardizes continuous variables and uses centered, drop-first
one-hot coding with equal-variance block weighting for categorical variables.
The category vocabulary is declared from the external data codebook, rather
than learned from assessment values. Unknown categories raise an error.
These choices define the geometry of the fitted Gaussian model; encoded
categorical columns do not supply a categorical generative likelihood.

Capacity selection compares 0, 1, 2 and 3 components using two raw-variable
cell folds (seed 935; candidate-fit seeds 935 and 936 for the two folds). Each fold fits a fresh encoder on its training cells.
The one-standard-error rule uses encoded probe RMS, which combines the
chosen scaling and block weights. It is not an error in millimetres or grams,
nor a test of biological explanatory power. Candidates use 200 fixed
iterations with stopping rules disabled; their convergence is not certified.
The selected capacity is 3, the upper end of this declared comparison. This
is not evidence that 3 is globally optimal. Assessment cells do not determine
the candidate range or selection rule.

## Check the final numerical endpoint

The final fit uses initialization seed 936, 50 broad-prior iterations and an
RMS plateau rule with window 50 and absolute/relative tolerances of 1e-6,
under a 2000-iteration cap. It reaches that rule after 130 iterations. A
separate 4000-iteration fit with stopping disabled provides a numerical
comparison. Relative changes in reconstructed means and predictive variances
are about 6.95e-15 and 3.43e-15; both pass the prospectively recorded 1% check.
This endpoint comparison is neither a global-optimum guarantee nor posterior
calibration. Inputs and both fitted endpoints are saved before the checks;
failed checks stop the example instead of silently changing the design.

## Compare the declared reconstruction workflows

The mean-imputation-plus-PCA baseline uses the same fitted training encoder
and the same selected component count. It is not independently tuned. Its
input missing entries are replaced by training-column means before PCA.
Complete-case PCA can fit only 262 training rows. The example reports that
count and its fitted components, but supplies no missing-cell assessment
score: projecting incomplete rows would require an additional missing-data
rule.

All 80 withheld numerical cells contribute to the following RMSE values.
The methods have different fitted objectives; these results describe this
single split and declared preprocessing, without uncertainty estimates for
their difference or a general ranking.

| Variable | Cells | VBPCA RMSE | Mean-imputation + PCA RMSE | Units |
| --- | ---: | ---: | ---: | --- |
| Bill length | 21 | 3.327 | 3.731 | mm |
| Bill depth | 22 | 1.048 | 1.031 | mm |
| Flipper length | 19 | 6.299 | 6.455 | mm |
| Body mass | 18 | 306.7 | 380.1 | g |

The figure shows the body-mass cells in source-row order, with observed
values, reconstructed means and approximate pointwise predictive intervals.
The affine encoder's weights convert predictive variance back to squared
input units. These Normal-approximation intervals include observation noise;
they are not simultaneous intervals or demonstrated calibrated intervals.
See the [uncertainty guide](posterior-uncertainty.md) for the distinction
between reconstruction and observation uncertainty, and the
[model limitations](../limitations.md) before interpreting
encoded mixed-data fits.
