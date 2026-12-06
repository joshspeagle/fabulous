# Calibration

Calibration estimates, at every θ, how the statistic behaves when the data come from θ.
fabulous fits this from n simulated pairs: θᵢ drawn from a proposal r(θ), and xᵢ
simulated at θᵢ, so that each pair gives one value λ(xᵢ; θᵢ) of the statistic's law at
θᵢ. A regression across θ then pools neighboring pairs, so one simulation per θ is
enough.

```{image} /_static/figures/critical-value-light.svg
:class: only-light
:alt: A cloud of calibration statistics against θ, rising toward both ends. The exact 90% critical value is a dashed curve through the cloud, and the learned critical value follows it closely, with small wiggles that grow at the ends of the range.
```
```{image} /_static/figures/critical-value-dark.svg
:class: only-dark
:alt: A cloud of calibration statistics against θ, rising toward both ends. The exact 90% critical value is a dashed curve through the cloud, and the learned critical value follows it closely, with small wiggles that grow at the ends of the range.
```

*Calibration statistics of a Gaussian whose noise grows away from θ = 0
(`fab.examples.Heteroscedastic`), the exact 90% critical value and the one learned by
`fab.Calibrator` from 20,000 pairs.*

`fab.Calibrator` offers four methods:

- **`"quantile"`** fits the critical value $\hat c_\alpha(\theta)$ at each requested level by quantile regression of λ on θ.
- **`"pvalue"`** fits the survival function G(t ∣ θ) = P(λ ≥ t ∣ θ) at all levels at once, with a classifier that is monotone in the cutoff t; its p-values give every level from one fit. This is the default when no levels are given.
- **`"conformal"`** uses one cutoff for every θ: split conformal prediction. It covers on average over r(θ), not at each θ, and serves as a baseline.
- **`"partition"`** applies split conformal within the cells of a regression tree on θ, a middle ground between the two.

A learned critical value is an estimate, so the coverage it gives at θ is close to
1 − α, not exactly equal. The error is a calibrator's estimation error seen on the
probability scale. It is largest where the proposal puts few points, at the edges of its
support, and where the statistic's law changes quickly with θ, and it shrinks as the
calibration budget grows. fabulous warns when the budget is small for the level, and its
[diagnostics](coverage.md) measure the coverage that results.
