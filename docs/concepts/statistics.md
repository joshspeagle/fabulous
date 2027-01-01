---
myst:
  html_meta:
    description: Which test statistic fits a posterior, a likelihood ratio or a point predictor, and why the choice changes the size of the confidence sets.
---

# Statistics

For a proposed Gaussian mean, the squared difference between the observed value and the mean is one way to measure agreement. With a trained posterior, the negative log density at the candidate mean is another. Both are test statistics. In Fabulous, larger values of $\lambda(x;\theta)$ mean greater disagreement between the data $x$ and the candidate $\theta$.

The statistic determines which candidates receive stronger evidence against them. With exact calibration, any fixed statistic can give valid confidence sets. A statistic that distinguishes plausible candidates well can give smaller sets at the same coverage. With learned calibration, also check how accurately the calibrator estimates the statistic's conditional distribution.

| What your model provides | Statistic |
| --- | --- |
| A posterior log density | {class}`~fabulous.LogPosterior` |
| A posterior log density and a prior density | {class}`~fabulous.PosteriorRatio` |
| Posterior samples, or a predicted mean and optional covariance | {class}`~fabulous.Waldo` |
| A likelihood-to-evidence ratio, or a likelihood | {class}`~fabulous.ACORE` or {class}`~fabulous.BFF` |
| A custom score with the signature `fn(theta, x)` | {class}`~fabulous.Statistic` |

Train the model, calibrate its statistic and check the coverage on [separate sets of simulations](data-split.md). When building sets, evaluate the same statistic you calibrated.

The [model guide](../how-to/wrap-your-model.md) shows how to construct each statistic. {ref}`theory-statistics` gives the formulas.
