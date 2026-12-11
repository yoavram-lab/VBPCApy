# When to use VBPCApy

Choose a method for the quantity you want to predict and the structure your
model needs. VBPCApy fits one linear Gaussian factor model to an incomplete
numeric or encoded table. Its variational factor and reconstruction variances
are useful summaries when those assumptions are appropriate; native missing
values do not guarantee unbiased estimates or calibrated intervals.

| Need | Nearby tools | Relationship to VBPCApy |
| --- | --- | --- |
| Linear dimension reduction of a complete numeric table | [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) | SVD-based PCA is a direct baseline; compare held-out behavior if incomplete observations motivate another model. |
| Predictive features after filling missing values | [scikit-learn imputers](https://scikit-learn.org/stable/modules/impute.html), optionally followed by PCA and a supervised estimator | Fit all preprocessing inside training folds. VBPCApy offers a different unsupervised factor-model route, rather than a universal improvement over imputation. |
| Probabilistic PCA and interpolation with incomplete observations | [pca-magic / ppca](https://github.com/allentran/pca-magic) | This implementation fits PPCA with missing data. VBPCApy instead supplies the Ilin–Raiko variational Bayesian treatment, approximate posterior variances and its documented estimator/preprocessing interfaces. This comparison does not establish equal targets or interchangeability. |
| A custom likelihood or hierarchical model with variational inference | [PyMC and ADVI](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.ADVI.html) | A general modelling framework lets you specify another probabilistic model. VBPCApy supplies a fixed factor-model implementation, not a general inference engine. |
| Multi-view, multi-omics or sample-group integration | [MOFA](https://biofam.github.io/MOFA2/) | Specialized multi-view factor modelling addresses structure beyond a single encoded VBPCApy table. |
| Factor analysis of numerical and categorical variables | [Prince FAMD](https://maxhalford.github.io/prince/famd/) | FAMD explicitly targets mixed-data factor analysis. VBPCApy applies its Gaussian model to encoded variables; its decoded category probabilities are approximate. The preprocessing, weighting and statistical targets are not interchangeable. |

These are scope comparisons based on the linked projects' documentation, not
runtime benchmarks or recommendations based on comparative accuracy tests.
Check each tool's current input, missingness and model assumptions before use.
No additional package above is required to use VBPCApy.

## Start with an existing workflow

- Follow the [capability index](../index.md#find-the-capability-you-need) to find an example for each interface.
- Use [row-wise validation](../howto/sklearn-recipes.md) for new samples and [raw-variable cell validation](../concepts/model-selection.md) for missing cells of the same samples.
- Read [assumptions and limitations](../limitations.md) and compare relevant fit summaries with a longer fit as in the [uncertainty tutorial](../tutorials/posterior-uncertainty.md).
- The [algorithm reference](https://www.jmlr.org/papers/v11/ilin10a.html) describes the missing-data PCA and variational Bayesian approach implemented here.
