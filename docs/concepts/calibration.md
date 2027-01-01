---
myst:
  html_meta:
    description: How calibration learns critical values or p-values as functions of the parameters from simulations, and what each method estimates.
---

# Calibration

A noisy part of parameter space can produce more extreme test statistics than a quiet part. Calibration estimates how extreme a statistic must be before you reject each candidate parameter value.

Draw parameters $\theta_i$ from a proposal $r(\theta)$ and simulate $x_i$ at each draw. Each pair gives one value $\lambda(x_i;\theta_i)$. These calibration pairs must be [separate from the pairs that trained the model](data-split.md). A fitted model pools information across parameter values to estimate the statistic's conditional quantile or tail probability.

```{fab-figure} critical-value
:alt: Calibration statistics spread out toward the edges. A learned critical value is drawn over the exact curve, which rises toward the edges.

For a Gaussian with noise that increases away from zero, the dashed line gives the exact 90% critical value. The solid line uses 20,000 simulated pairs, of which 2,000 are shown.
```

(calibration-levels)=
## Choose what to estimate

| Method | What it estimates |
| --- | --- |
| `"quantile"` | A conditional critical value for each specified level. |
| `"pvalue"` | The conditional probability of a statistic at least as large as the observed value. One fit supports multiple levels. |
| `"quantile_conformal"` | Conditional critical values with a cross-fitted conformal correction. The coverage bound averages over the proposal. |
| `"partition"` | A split-conformal critical value in each cell of a partition of parameter space. |
| `"marginal_conformal"` | A single split-conformal critical value, with coverage averaged over the proposal. |

`Calibrator(method="auto")` selects quantile calibration when you supply `levels`, and p-value calibration otherwise. See the [calibrator guide](../how-to/choose-a-calibrator.md) for a comparison on problems with known coverage.

## Check where calibration has support

Learned thresholds can under- or over-cover. A sparse proposal, a boundary, or a rapidly changing conditional distribution can make the fit inaccurate. Put calibration simulations throughout the parameter range where you intend to make inferences. Use independent simulations to [measure local coverage](coverage.md), especially in areas with sparse calibration data.

(calibration-infinite)=
## Infinite statistics

A statistic can be infinite, for example where a posterior gives the true parameter no density. Infinity counts as its largest value. Where more than a fraction $\alpha$ of the statistics at $\theta$ are infinite, the exact critical value is infinite, and the sets contain $\theta$ whatever the observation. Such sets cover and say little about $\theta$, so a `CalibrationWarning` gives the share of infinite critical values. `critical_values` gives this warning with every method, and the sets give it with `"quantile"` and `"quantile_conformal"` alone, since the other methods compute sets from p-values. Where infinite statistics are rarer, the critical value is finite and an infinite statistic excludes $\theta$. It also excludes every $\theta$ outside the calibration parameters or in a gap between them, whatever the critical value, since no pair there shows how often the statistic is infinite.

(calibration-check)=
## What `fit` checks

With exact critical values, a fraction $\alpha$ of the calibration pairs near any $\theta$ has a statistic above the critical value at its own $\theta$. `fit` counts these pairs among the 100 nearest to each $\theta$ and, beyond 10,000 pairs, also among the nearest 1%. Where there are more than chance explains, a `CalibrationWarning` names the range of $\theta$, the share of its pairs above the critical value, and what to do: simulate more pairs there, or use a learner that follows sharper changes, such as `boosting_quantile()`. The [regressor tutorial](../tutorials/regressor.md) shows a third remedy, a statistic whose law changes less with $\theta$. For one parameter, `fab.plot.critical_values` shades every range that `fit` flagged, over the statistics of test pairs ([example](../gallery/plots.md)).

At most 5% of fits with exact critical values give the warning. It finds a large error over a range that holds about 100 pairs, and misses smaller or narrower ones. The table gives the fits that warn with `"quantile"` at level 0.9:

| Law of the statistic | Pairs | Fits that warn |
| --- | --- | --- |
| Smooth, one parameter | 10,000 | 15 of 400 |
| Smooth, two parameters | 10,000 | 3 of 200 |
| The first statistic of the regressor tutorial, whose sets miss $\theta = 0.1$ | 20,000 | 10 of 10 |
| Noise whose scale varies by a factor $10^3$, and so the statistic by $10^6$, which the critical values follow | 10,000 | 0 of 10 |
| A step in the scale by a factor 2 | 10,000 | 28 of 100 |
| The same step | 50,000 | 16 of 20 |
| A scale that falls by a factor 10, mostly within 3% of the range | 10,000 | 0 of 20 |

No warning is therefore no evidence of coverage: with 10,000 pairs, the sets for the step cover about 0.8 just above it in most of the fits that are silent. The check also cannot see a learner that memorizes its pairs, since `"quantile"` and `"pvalue"` are compared with the pairs that they were fitted on. In several dimensions neighbors lie far apart: of 10,000 pairs, the 100 nearest span about 10% of the range of each of two parameters, and 40% of each of five, so only an error that extends that far shows. With `"pvalue"` and 10,000 pairs, 6 of 200 fits warn on the smooth law of one parameter and 15 of 200 on that of two, where its network errs more. With 50,000 pairs these are 1 of 30 and 8 of 30, and the sets of the 8 cover 0.86 to 0.90 over the range named. `"marginal_conformal"` and `"partition"` are not checked, because their guarantee is an average over $\theta$.

The [calibration budget guide](../how-to/size-the-budget.md) discusses how many simulated pairs you may need. The [theory and notation](../theory.md) gives the exact tests and the assumptions behind conformal bounds.
