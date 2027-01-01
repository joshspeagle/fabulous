---
file_format: mystnb
kernelspec:
  name: python3
myst:
  html_meta:
    description: Every warning that fabulous gives, by class, with its message, what it means for the confidence sets, what to do, and how to silence it.
---

# Warnings

A warning reports a condition that can make sets or diagnostics inaccurate. The computation continues and returns its result. Every warning of the package belongs to one of these classes:

| Class | What can be inaccurate |
| --- | --- |
| [`CalibrationWarning`](#warnings-calibration) | the critical values or p-values, or the size of the sets |
| [`GridWarning`](#warnings-grid) | the ends, the intervals and the volume of a set on a grid |
| [`SamplingWarning`](#warnings-sampling) | the volume, the intervals and the members of a set that `Calibrator.sample_sets` describes |
| [`DataReuseWarning`](#warnings-reuse) | a diagnostic on pairs that also calibrated |
| [`DiagnosticWarning`](#warnings-diagnostic) | a coverage or power report |

In the messages below, … stands for a value that the message gives.

## Read, silence or raise warnings

The message names the condition, how often it occurs, and usually what to change. This calibration has 1,000 pairs, and its grid ends at θ = 2:

```{code-cell} python
import warnings

import fabulous as fab

model = fab.examples.GaussianMean()
theta_calibration = model.prior.sample(1_000, rng=0)
x_calibration = model.simulate(theta_calibration, rng=1)
calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
grid = fab.Grid.regular([-2, 2], 81)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    calibrator.fit(theta_calibration, x_calibration)
    sets = calibrator.confidence_sets(grid, [[1.0]])
for each in caught:
    print(f"{each.category.__name__}: {each.message}\n")
```

Silence a warning when you know its cause and the cause does not matter for your result. Name a part of its message, and limit the filter to the lines that give the warning. The pattern must match from the start of the message, so it begins with `.*`:

```{code-cell} python
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", ".*touch the grid's boundary", fab.GridWarning)
    sets = calibrator.confidence_sets(grid, [[1.0]])
```

A filter on a class, such as `warnings.simplefilter("ignore", fab.GridWarning)`, also hides the other messages of that class. All the classes are subclasses of `fab.FabulousWarning`. In an unattended pipeline, turn them into errors:

```python
warnings.simplefilter("error", fab.FabulousWarning)
```

By default Python shows a warning once for each line of code that gives it. A second call from the same line in a loop can be silent.

(warnings-calibration)=
## `CalibrationWarning`

### Few calibration pairs

> … calibration pairs are few for level … with …: about … would give 20 pairs beyond the cutoff in each, and the local coverage error grows as the number shrinks

**When.** At `fit`, for the highest level given or for 0.95 without `levels`. Methods that give p-values check again at the level of the sets.

**What it means.** The sets still aim at the nominal level, but their coverage can be farther from it at some θ. At the number of pairs that the message names, the standard deviation of the local error is about a fifth of α.

**What to do.** Simulate more pairs, lower the level, or calibrate fewer parameters. The [budget guide](../how-to/size-the-budget.md) explains the rule and measures the error.

### Critical values that are too low

> the critical values are too low at some θ, where the sets can under-cover: of the … neighboring calibration pairs with …, … have a statistic above the critical value of level …, where …% should (the largest excess; … of the calibration θ have one); …

**When.** At `fit`, for `"quantile"`, `"quantile_conformal"` and `"pvalue"`, if the calibration pairs contradict the learned critical values in some range of θ. At most 5% of fits with exact critical values give it.

**What it means.** In the range named, the sets contain the true θ less often than the level says.

**What to do.** Simulate more pairs in that range. If the warning remains, use the learner that the message names, or a statistic whose distribution changes less with θ. `fab.plot.critical_values` marks the ranges for one parameter. The [calibration page](#calibration-check) describes the check and the errors that it misses.

### Parameter values outside the calibration

> … of … parameter values lie in a gap of the calibration parameters or outside them, so the calibration extrapolates there; simulate calibration pairs that cover them

**When.** When critical values, p-values or sets are computed at θ, or at points of the grid, that are far from every calibration θ compared with the usual spacing.

**What it means.** No simulation supports the critical value at these θ, so the sets can wrongly include or exclude them.

**What to do.** Draw the calibration θ from a range that covers the grid, or shorten the grid. Silence the warning only if those θ are impossible. A set that ends before them is no sign that they do not matter, since a critical value that is extrapolated too low excludes them wrongly.

`Calibrator.sample_sets` also tests many θ outside the sets. It gives this warning for the members of the sets alone.

### Infinite critical values

> the critical value is infinite at … of the parameter values and levels, so every finite value of the statistic is accepted there; that is exact where more than α of the statistics are infinite, as at θ outside the support that a posterior declares, and elsewhere a larger calibration set, calibration θ in the support alone, or a lower level, gives a finite one

**When.** When `critical_values` returns infinity, and for `"quantile"` and `"quantile_conformal"` also when sets are built.

**What it means.** The sets contain these θ whatever the observation is. They cover and say nothing about these θ.

**What to do.** Draw the calibration θ from the support of the posterior alone. If the statistic is finite everywhere, the calibration set is too small for the level, so add pairs or lower the level. See [infinite statistics](#calibration-infinite).

### Levels below 0.5

> levels are confidence levels 1 − α, and at … most sets miss θ; for α = … pass levels=…

**When.** When every level given is below 0.5.

**What it means.** `levels=0.1` asks for sets that contain the true θ in 10% of cases.

**What to do.** Pass 1 − α, such as `levels=0.9` for α = 0.1. If you want sets of a low level, silence the warning.

### Crossed quantiles

> the quantile estimates crossed at … of the parameter values and were rearranged; a larger calibration set reduces crossing

**When.** With several `levels`, if the learner's critical value of a higher level is below that of a lower level at some θ.

**What it means.** The critical values at each θ are sorted, so the sets of a higher level always contain those of a lower one. The crossing shows that the error of the learner is as large as the distance between the levels.

**What to do.** Simulate more pairs. If the levels are close together, such as 0.90 and 0.91, a small share of crossings is expected and can be silenced.

### An estimator that misses its level

> the estimator …; check that it minimizes the pinball loss at the level it is given, and that the budget leaves enough pairs beyond it

**When.** At `fit` with an `estimator` of your own for `"quantile"` or `"quantile_conformal"`. The message says which share of the calibration statistics lies above the fit at a level, or that the fits of several levels are the same.

**What it means.** The estimator does not learn the quantile that it was asked for, so the coverage is wrong on average over θ.

**What to do.** Check that the estimator is a quantile regressor and that nothing fixes its level. Otherwise reduce its regularization or add pairs. The section [Use another learner](#own-learner) lists what the calibrator accepts.

### An estimator that is not monotone

> the estimator's survival function increases in the cutoff at … of the calibration parameters; a classifier monotone in its first feature gives nested threshold sets

**When.** At `fit` with a classifier of your own for `"pvalue"`.

**What it means.** A larger statistic can get a larger p-value, so an observation that disagrees more with θ can be accepted where one that disagrees less is rejected. `critical_values` raises at such θ.

**What to do.** Use a classifier that is monotone in its first feature, such as `boosting_monotone(p)` of `fab.calibration.backends` for p calibration parameters.

### A discrete statistic without observations

> the statistic is discrete, but without the calibration observations its values at θ are unknown, so its cutoffs or p-values cannot be placed relative to them and the sets may lose part of an atom's probability; use fit(theta, x) instead

**When.** At `fit_statistics` with a discrete statistic, for `"quantile"`, `"quantile_conformal"` and `"pvalue"`.

**What it means.** A critical value just below one of the values of the statistic excludes that value and its whole probability, so the sets can cover too rarely.

**What to do.** Call `fit(theta, x)` with the observations.

### Clipped probabilities of a classifier

> the classifier's probability was clipped to […, 1 - …] on … of pairs; its log ratios there are bounds, not estimates

**When.** When a classifier used as a ratio estimator returns probabilities at 0 or 1 for more than 1% of the pairs.

**What it means.** The statistic cannot order the θ of these pairs. The calibration still holds, and the sets can be longer than those of a classifier with finite log ratios.

**What to do.** Use a classifier with smoother probabilities, such as a regularized one or a boosting model in place of a random forest or a decision tree.

### A posterior built from a likelihood network

> the density of an sbi posterior built from a likelihood network leaves out p(x), so its sets cover but are longer than they need to be; use the network that trainer.train() returns, as fab.BFF(fab.adapters.SbiLikelihood(network), reference=...) or fab.ACORE(...)

**When.** When an `sbi` posterior made from a likelihood network, as `NLE` gives, becomes a statistic.

**What it means.** The sets cover, and they are longer than those of the same network used as a likelihood.

**What to do.** Use the network itself, as the [guide to `sbi` likelihoods and ratios](../how-to/calibrate-sbi-likelihoods-and-ratios.md) shows.

(warnings-grid)=
## `GridWarning`

A calibrated test decides at each θ of the grid. These warnings concern the points between and beyond the grid, which the test did not see. `Calibrator.contains` needs no grid and gives none of them.

### Sets at the boundary of the grid

> … of … sets touch the grid's boundary and may be truncated there; a grid over a wider or finer range represents them better

**When.** When a set contains a point at an end of the grid.

**What it means.** The set can continue beyond the grid. Its ends, its volume and any power report from it can then be too small.

**What to do.** Widen the grid, with calibration pairs over the wider range. If θ cannot lie beyond that end, as a rate cannot be negative, pass `support=[0, np.inf]` to `fab.Grid.regular`, and that end no longer counts.

### Sets that cover the whole grid

> … of … sets cover the whole grid, which may be truncating them; a grid over a wider or finer range represents them better

**When.** When a set contains every point of the grid.

**What it means.** The observation does not constrain θ within the grid. Either the grid is too narrow or the statistic has little power for this observation.

**What to do.** Widen the grid as above. If the grid holds every possible θ, give it its `support`.

### Sets narrower than ten spacings

> … of … sets span fewer than … grid spacings along an axis; a grid over a wider or finer range represents them better

**When.** On a regular grid, when a set is narrow along some parameter.

**What it means.** The ends of a set are known to within one spacing of the grid, which is then more than a tenth of its width. Volumes have errors of that size.

**What to do.** Use more grid points, or a second grid around the set, as in [Zoom in on the set](../how-to/go-beyond-a-grid.md).

### Intervals from an irregular grid

> the grid is not regular, so the intervals are the inner projection [min, max] of each set's points

**When.** When `intervals` is called for sets on a grid of sampled or unevenly spaced points.

**What it means.** The set extends beyond the interval by an unknown part of the distance to the next point.

**What to do.** Use `fab.Grid.regular` for intervals to report.

### A range read as two values

> … … is read as two parameter values; for the range between them pass fab.Grid.regular(…, n), with n points, and for the two values a list

**When.** When a tuple of two increasing numbers, such as `(-5, 5)`, is passed to an argument that takes a grid. The message starts with the argument, as in “the grid (-5, 5)” or “theta (-5, 5)”. These are the grids of sets, p-values and reports, `nuisance_grid`, the θ of `coverage_exact` and `power_exact`, the references of `BFF` and the grid of `hpd_indicators`.

**What it means.** The function used the values −5 and 5 alone, and none between them.

**What to do.** Pass `fab.Grid.regular((-5, 5), 501)`. To use the two values, pass `[-5, 5]`.

### Credible regions narrower than the grid

> … of … highest-posterior-density regions are too narrow for the grid, so the coverage of those regions can be wrong by several percentage points; use a grid of smaller spacing

**When.** When `fab.hpd_indicators` computes credible regions of a posterior that is narrow compared with the spacing of the grid.

**What it means.** The region that the grid gives differs from that of the posterior, and so does its coverage.

**What to do.** Use a finer grid. The docstring of {func}`~fabulous.hpd_indicators` gives the spacing that a Gaussian posterior needs.

(warnings-sampling)=
## `SamplingWarning`

`Calibrator.sample_sets` describes sets by draws of θ. These warnings concern that description. The test behind it, which `SampledSets.contains` evaluates at any θ, stays valid. Each warning is given once for all the observations and levels of a call.

### Sets that were not found

> … of … sets were not found near the start, which does not show that they are empty; pass start, draws of θ or a posterior, where the set is

**When.** When the search, or the draws after it, meet fewer than 2p + 1 members of a set of p parameters. A row that `start` repeats counts once.

**What it means.** The set can be empty, far from the start, or very small beside it. Its volume and intervals are NaN, and `found` is False.

**What to do.** Pass `start`, draws of θ around a value that `Calibrator.contains` accepts. Without `start`, the search begins at the posterior of the statistic, so check that posterior for this observation.

### Volumes with a larger error than asked for

> the volumes of … of … sets have relative standard errors up to …, above the error … asked for, after max_calls tests of θ; raise max_calls, or accept the error

**When.** When a set fills a small part of the ellipsoid around it, as strongly curved sets do, or when `error` is small.

**What it means.** `volume_error` holds the error that was reached for each set. The intervals are also less accurate, since their search starts from fewer members.

**What to do.** Raise `max_calls`. Four times as many draws halve the error. If the error that was reached is small enough for your use, silence the warning.

### Sets that reach past the region drawn from

> … of … sets reach the edge of the region drawn from or lie partly beyond it, so their volumes and intervals may be too small; pass as start θ that the set accepts, drawn uniformly from a box wider than its intervals, or pass support if θ has bounds

**When.** When members lie in the outer 1% of the ellipsoid, after it was enlarged once, or when the search for the intervals finds members outside it by more than 20% of its radius.

**What it means.** The ellipsoid can cut off a part of the set, which then is in neither the volume nor the draws. In tests on sets of known shape, the warning came for 99% of the sets that lost more than 1% of their volume, and for few of those that lost less than 0.1%. The sets had 1 to 10 parameters and were Gaussian, curved, skewed or heavy-tailed. A set that also has a larger error than asked for gives both warnings. A set without an end, where the statistic does not constrain some parameter, always gives this one.

**What to do.** If the parameters have bounds, pass them as `support`. Otherwise start again from θ that cover the whole set. For observation 0 at the level 0.9:

```python
low, high = sets.at(0.9).intervals()[0, 0].T
margin = 0.1 * (high - low)
box = fab.Grid(rng.uniform(low - margin, high + margin, (1_000_000, len(low))))
start = calibrator.confidence_sets(box, x[:1], 0.9).points(0, 0.9)
again = calibrator.sample_sets(x[:1], 0.9, start=start)
```

A wider posterior as `start` often does not help a strongly curved set. If the box gives fewer than 2p + 1 accepted θ, `sample_sets` refuses them, and the volume stays a lower bound within its error.

(warnings-reuse)=
## `DataReuseWarning`

> … of … diagnostic parameter values are among the calibration parameters, so the diagnostics are optimistic there; diagnose on pairs simulated apart from the calibration set

**When.** When a method that takes test pairs, such as `coverage`, `power`, `diagnose`, `score` or `pvalues_at`, gets a θ that is also a calibration θ. Values of θ can also be equal without reuse: independent draws in float32 repeat some values, and a design can have several pairs at each θ. So for θ in float32 the warning is given only when the test θ share more values with the calibration θ than independent pairs do, and `score` gives none when 1% or more of the calibration θ repeat an earlier one. Pairs that are reused can then go unreported.

**What it means.** If the pairs are the calibration pairs, the reported coverage is higher than that for new observations.

**What to do.** Simulate new pairs, or split the simulations before the fit ([why](../concepts/data-split.md)). The check compares θ alone, and a function that gets indicators in place of sets cannot make it. You can silence the warning when the observations are new and only the values of θ repeat, as with test pairs at chosen θ or a test of one value for a new observation.

(warnings-diagnostic)=
## `DiagnosticWarning`

### Too few test pairs

> … pairs are too few to estimate a function of the parameters, so the estimate is the average over all of them at every point; use at least …, and many more to resolve where the coverage or the volume changes

**When.** When `coverage` or `power` gets fewer than 30 pairs.

**What it means.** The report is one number, the average over the test pairs, repeated at every θ. It cannot show where the coverage falls short.

**What to do.** Simulate more test pairs. A few thousand show a shortfall of several percentage points over a part of the range ({ref}`theory-local-test`).

### Test pairs that do not reach the report

> … of … points of the report lie in a gap of the held-out parameters or outside them, so the estimate extrapolates there; report where held-out pairs were simulated, or simulate pairs that cover those points

**When.** When the grid of a report has θ far from every test θ.

**What it means.** The estimate at these θ is that of the nearest test pairs, and its band is no measure of its error there.

**What to do.** Shorten the grid of the report, or simulate test pairs there.

### Too few refits

> n_boot=… refits are too few for a … band, which comes out too narrow; use at least …, or n_boot=0 for a report without a band

**When.** When `n_boot` is between 1 and 38.

**What it means.** The band runs between the 2.5% and 97.5% quantiles of the refits, and those of so few refits lie too close together.

**What to do.** Use at least 39 refits, or `n_boot=0` if you need the estimate alone.
