# Calibration

A noisy part of parameter space can produce more extreme test statistics than a quiet part. Calibration estimates how extreme a statistic must be before you reject each candidate parameter value.

Draw parameters $\theta_i$ from a proposal $r(\theta)$ and simulate $x_i$ at each draw. Each pair gives one value $\lambda(x_i;\theta_i)$. A fitted model pools information across parameter values to estimate the statistic's conditional quantile or tail probability.

```{fab-figure} critical-value
:alt: Calibration statistics spread out toward the edges. A learned critical value tracks the exact curve closely in the middle and deviates near the edges.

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

The [calibration budget guide](../how-to/size-the-budget.md) discusses how many simulated pairs you may need. The [theory and notation](../theory.md) gives the exact tests and the assumptions behind conformal bounds.
