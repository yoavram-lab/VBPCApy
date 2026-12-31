# Algorithm Overview

VBPCApy implements the Variational Bayesian PCA (VB-PCA) algorithm described by
Ilin and Raiko (2010), with extensions for missing data, sparse masks, and
Automatic Relevance Determination (ARD).

Before interpreting a fit, read the [modelling assumptions and limitations](../limitations.md):
missingness ignorability, the Gaussian treatment of encoded categorical data,
variational uncertainty, initialization and stopping all matter.
The native estimator accepts samples × features; the equations below use the
feature-first orientation of the low-level solver.

## Generative model

VB-PCA assumes the following generative process for an observed data matrix
$X \in \mathbb{R}^{D \times N}$ ($D$ features, $N$ samples):

$$
X = A S + \mu \mathbf{1}^T + \varepsilon
$$

where:

- $A \in \mathbb{R}^{D \times K}$ is the **loading matrix** ($K$ latent components),
- $S \in \mathbb{R}^{K \times N}$ is the **score matrix** (latent representations),
- $\mu \in \mathbb{R}^{D}$ is the **bias** (per-feature mean), and
- $\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$ is isotropic noise with variance $V = \sigma^2$.

## Variational inference

Rather than computing the exact posterior $p(A, S, \mu \mid X)$, VB-PCA
approximates it with a factorised Gaussian:

$$
q(A, S, \mu) = \prod_i q(A_i) \prod_j q(S_j) \, q(\mu)
$$

The algorithm maximises the **Evidence Lower Bound (ELBO)**, equivalently
minimising the **variational free energy** (negative ELBO), by alternating
between:

1. **E-step (scores):** update each $q(S_j)$ given current loadings and noise.
2. **E-step (loadings):** update each $q(A_i)$ given current scores and noise.
3. **M-step (noise):** update the noise variance $V$.
4. **Bias update:** update $q(\mu)$ if `bias=True`.

Each update has a closed-form Gaussian solution. The posterior covariances
$\text{Av}_i$ (per-row loading covariance) and $\text{Sv}_j$
(per-column score covariance) are maintained throughout.

## Automatic Relevance Determination (ARD)

ARD places a hierarchical prior on the loading columns:

$$
p(A_{\cdot k}) = \mathcal{N}(0, V_{a,k} I)
$$

where $V_a = (V_{a,1}, \dots, V_{a,K})$ are per-component prior variances.
After the warm-up described below, each is re-estimated every iteration as

$$
V_{a,k} = \frac{\lVert a_k \rVert^2 + \operatorname{tr}\Sigma_{a_k} + 2\,\text{hp\_va}}
{(p + 2\,\text{hp\_vb}) / f},
$$

with $p$ features and $f$ the observed fraction of entries. Components whose
$V_{a,k}$ shrinks toward zero are effectively pruned: their loadings are pulled
to zero, providing automatic model complexity control.

### ARD-related parameters

| Parameter | Role |
|-----------|------|
| `hp_va` | Added to the numerator of the $V_a$ update. Small values let unused components shrink toward zero (strong pruning); larger values put a floor of about $2\,\text{hp\_va} f / p$ under every $V_{a,k}$. Also enters the bias prior variance. |
| `hp_vb` | Added to the denominator; larger values shrink every component's prior variance. |
| `hp_v` | Hyperprior term in the noise variance update, $V = (\text{residual} + 2\,\text{hp\_v}) / (n_{\text{obs}} + 2\,\text{hp\_v})$. |
| `niter_broadprior` | Number of warm-up iterations with $V_a$ held at `va_init` before ARD updates start; convergence checks also wait for it. |
| `va_init` | Initial (broad) prior variance for the loadings and bias. |

During the first `niter_broadprior` iterations, $V_a$ is held at a large value
(`va_init`) so the model can find reasonable loadings before ARD shrinkage begins.
`recommend_config()` sets `niter_broadprior=0` and larger `hp_va`/`hp_vb` than
the core defaults, which weakens pruning.

### Inspecting pruning

After fitting, `VBPCA` exposes:

- `prior_variances_`: the final $V_a$, and `bias_prior_variance_`;
- `component_relevance_`: each returned component's share of reconstruction
  energy, $\lVert a_k \rVert \lVert s_k \rVert$ normalized to sum to one;
- `effective_rank(threshold=0.01)`: the number of components above a relevance
  threshold;
- `prior_trace_`: $V_a$ at every iteration when fitted with
  `record_prior_trace=True`.

### Update order

With `rotate2pca`, every iteration rotates the loadings and scores to a PCA
orientation, which can mix and reorder components. In the MATLAB-compatible
order (`variance_update_order="legacy"`, selected by
`compat_mode="strict_legacy"`), $V_a$ and $V_\mu$ are updated *before* that
rotation, so the loadings update applies each prior variance to a column it was
not estimated from, and the returned $V_a$ need not line up with the returned
components. `variance_update_order="post_rotation"` (selected by
`compat_mode="modern"`) re-estimates them after the rotation and once more from
the returned loadings, so `prior_variances_` matches the returned components.

## Factorial posterior (VBPCAd)

`FactorialVBPCA` fits the same generative model and priors with a simpler
approximation, the VBPCAd algorithm of Ilin and Raiko (2010, Section 6.3 and
Appendix D). Every loading, score and mean has its own independent Gaussian:

$$
q(A, S, \mu) = \prod_{i,k} q(a_{ik}) \prod_{k,j} q(s_{kj}) \prod_i q(\mu_i).
$$

No covariance between components is stored. With $n_{\text{obs}}$ observed
entries, an iteration costs about $n_{\text{obs}} K$ operations instead of
$n_{\text{obs}} K^2$, and memory grows with the size of the factors.

The paper minimizes the objective by a gradient method, because updating one
parameter at a time can be slow. This implementation does update one mean and
variance at a time:

$$
\tilde s_{kj} = V \Big/ \Big(V + \sum_{i \in O_j} (\bar a_{ik}^2 + \tilde a_{ik})\Big),
\qquad
\bar s_{kj} = \frac{\tilde s_{kj}}{V} \sum_{i \in O_j} \bar a_{ik}
  \Big(x_{ij} - \bar\mu_i - \sum_{l \ne k} \bar a_{il} \bar s_{lj}\Big),
$$

where $O_j$ holds the features observed in sample $j$, bars are means and tildes
variances. Loadings are updated the same way with prior variances $V_{a,k}$.
No step size is needed and, once the broad-prior iterations end, the objective
never increases, up to rounding. Its value after each iteration is stored in
`objective_`. The price is that some fits need many iterations.

There are further differences from the paper. Two joint moves usually
speed up convergence: each iteration moves scale between loadings and scores to where the
objective is smallest, and the factors are rotated once to principal axes when
the broad-prior iterations end. The hyperparameters add inverse-gamma penalties on the
noise and prior variances. The data are divided internally by one overall
factor.

```python
import numpy as np
import scipy.sparse as sp
from vbpca_py import FactorialVBPCA

rng = np.random.default_rng(0)
rows, columns = np.nonzero(rng.random((300, 80)) < 0.3)
scores, loadings = rng.normal(size=(300, 3)), rng.normal(size=(80, 3))
values = np.sum(scores[rows] * loadings[columns], axis=1)
values += 0.3 * rng.normal(size=values.size)
x = sp.csr_matrix((values, (rows, columns)), shape=(300, 80))

model = FactorialVBPCA(n_components=20, random_state=0).fit(x)
print(model.effective_rank())
mean, variance = model.predict_cells([0, 1], [5, 6], return_variance=True)
```

Things to know before choosing it:

- It is a different approximation, not a faster route to the `VBPCA` result.
  Retained components, reconstructions and variances can all differ. Any
  procedure calibrated on `VBPCA` output needs its own check.
- Leaving out covariances can understate uncertainty.
- `converged_` means that the last change was small, not that the fit has reached
  its final values. We compared default fits with runs of 6000 iterations in 72
  simulated settings with 200 × 40 tables. In half of the converged fits the
  reconstructions differed by at most 0.2% of their standard deviation. With 10
  true components and 80% of cells missing, where little of the signal can be
  recovered, they differed by 1% to 20% and one retained component could differ.
  In all settings the error against the simulated signal was at most 1.2% larger
  than after the long run. Six low-noise or slowly settling fits reached the
  default `maxiters`.
- Data are standardized internally by one overall factor, so the fit does not
  depend on measurement units. `hp_va`, `hp_v` and `va_init` refer to the
  standardized values, so settings tuned for `VBPCA` do not carry over. Features
  on very different scales should still be standardized separately.
- Component selection by `select_n_components` still uses `VBPCA`.

## Missing data handling

When entries of $X$ are unobserved, VB-PCA restricts the likelihood terms to
observed entries only. Each update equation sums only over the observed subset,
and the posterior covariances adapt to the per-observation pattern of missingness.

For data with shared missingness patterns (many columns missing the same set of
rows), VBPCApy identifies unique patterns and reuses the covariance factorisation
across columns sharing a pattern, reducing computation.

## PCA rotation

The latent space is rotated to a PCA-like orientation where:

1. Score dimensions are uncorrelated (diagonal covariance).
2. Components are sorted by decreasing explained variance.

The rotation does not change the reconstruction; it reorients $A$ and $S$ for
interpretability. With `rotate2pca` (enabled by default) it is applied in every
iteration after the score update; otherwise once after convergence. See
[Update order](#update-order) for how the prior variances follow it.

## Cost function

The cost reported by `model.cost_` is the **negative ELBO** (variational free
energy). It includes:

- The expected log-likelihood over observed entries.
- KL divergences for $q(A)$, $q(S)$, and $q(\mu)$ against their priors.
- Entropy terms for the posterior covariances.

A decreasing cost indicates improving model fit. The cost is used as a
model-selection metric in [`select_n_components`](../api/model-selection.md).

## References

> Ilin, A., & Raiko, T. (2010). Practical Approaches to Principal Component
> Analysis in the Presence of Missing Values. *Journal of Machine Learning
> Research*, 11, 1957–2000.
