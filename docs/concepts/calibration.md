# Calibration

Calibration estimates, at every θ, how the statistic behaves when the data come from θ.
fabulous fits this from n simulated pairs: θᵢ drawn from a proposal r(θ), and xᵢ
simulated at θᵢ, so that each pair gives one value λ(xᵢ; θᵢ) of the statistic's law at
θᵢ. A regression across θ then pools neighboring pairs, so one simulation per θ is
enough.

```{fab-figure} critical-value
:alt: A cloud of calibration statistics against θ, rising toward both ends. The exact 90% critical value is a dashed curve through the cloud, and the learned critical value follows it closely in the middle, with errors that grow toward the ends of the range and a dip well below the exact curve at the right edge.

Calibration statistics of a Gaussian whose noise grows away from θ = 0
(`fab.examples.Heteroscedastic`), the exact 90% critical value and the one learned by
`fab.Calibrator` from 20,000 pairs, of which 2,000 are drawn. The learned curve errs
most at the edges, where the calibrator pools the fewest pairs.
```

`fab.Calibrator` offers five methods:

- **`"quantile"`** fits the critical value $\hat c_\alpha(\theta)$ at each requested level by quantile regression of λ on θ.
- **`"pvalue"`** fits the survival function G(t ∣ θ) = P(λ ≥ t ∣ θ) at all levels at once, with a classifier that is monotone in the cutoff t; its p-values give every level from one fit. This is the default when no levels are given.
- **`"quantile_conformal"`** fits `"quantile"` five times, each without one fifth of the pairs, and shifts the five fits by the scores of the pairs each did not see (CV+, a cross-fitted form of conformalized quantile regression). Its coverage on average over r(θ) is at least 1 − 2α − √(2/n) for any number of exchangeable pairs, with n their number rounded down to a multiple of five; at each θ it follows the learned shape, as `"quantile"` does.
- **`"marginal_conformal"`** uses one cutoff for every θ: split conformal prediction. It covers on average over r(θ), not at each θ, and serves as a baseline.
- **`"partition"`** applies split conformal within the cells of a regression tree on θ, a middle ground between the two.

A learned critical value is an estimate, so the coverage it gives at θ is close to
1 − α, not exactly equal. The error is a calibrator's estimation error seen on the
probability scale. It is largest where the proposal puts few points, at the edges of its
support, and where the statistic's law changes quickly with θ, and it shrinks as the
calibration budget grows. fabulous warns when the budget is small for the level, and its
[diagnostics](coverage.md) measure the coverage that results.

(calibration-levels)=
When the levels are known, name them: `"auto"` then picks `"quantile"`. On four exact
examples at level 0.90 with 10,000 pairs, the worst local deficit averaged over five
seeds was 0.061, 0.076 and 0.126 for `"quantile"` with its default learner against
0.010, 0.033 and 0.086 for `"pvalue"` with its default network on the three continuous
ones, and 0.028 against 0.030 on the discrete one: the smooth network errs less than the
trees, whichever method it serves. `"quantile"` also covers at the nominal level
on average over the proposal, up to sampling error: its pinball loss leaves a fraction
1 − α of the calibration statistics below the fit. A classifier has no such property at
a fixed level.
