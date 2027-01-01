---
myst:
  html_meta:
    description: Which results, errors and warnings of each version of fabulous differ from those of the version before, and what to change in your code.
---

# Upgrade to a new version

Find the version that you use, and read from there up to the new one. The [changelog](changelog.md) lists the new functions and arguments.

## From 0.7.0 to 0.8.0

Most code that ran under 0.7.0 runs unchanged, and objects pickled by it load. A coverage report pickled by 0.7.0 has one limit, given below.

### Results that change

**Names of the parameters.** A calibrator fitted on a data frame now gives the names of its columns to a grid without names, in `pvalues` and `confidence_sets`. The sets, their plots and their reports then have these names. In 0.7.0 the reports of `Calibrator.coverage` and `Calibrator.power` had them, and the sets did not. A `Grid` with names of its own keeps them. In `coverage_exact` and `power_exact`, the nuisance columns of a data frame now keep their names in the report. In 0.7.0 they were named ν.

**`CoverageReport.summary()` is longer.** For a report of `coverage` or `coverage_exact` it ends with the p-value of a test that coverage is at least nominal at every θ. The text before it is the same. Read numbers from the attributes of the report, such as `estimate` and `level`, or from `pvalue()`.

**The band of a coverage report without a missed pair.** Where all the pairs are covered, or none, the band is the exact 95% interval of the fraction over all pairs. In 0.7.0 it was [1, 1] or [0, 0] for 30 pairs or more.

**Levels.** A level in float32 is read as the decimal it was typed as, so `np.float32(0.9)` is 0.9. A p-value equal to α is rejected at every level. In 0.7.0 it was accepted at a few levels, such as 2/3.

**Color of the expected volume.** Over two parameters, `fab.plot.power` draws the volume in green, as `fab.plot.pairs` does. In 0.7.0 it had the color of high coverage.

### Input that raises

| Input | What to pass |
|---|---|
| a covariance for `Waldo` that is not symmetric | a symmetric covariance |
| θ with one column for a PyTorch distribution of several parameters | one column for each parameter |
| a `CoverageReport` whose `bins` do not agree in shape with each other or with `theta` | corrected arrays |
| a `grid` or `report_grid` of a report that has the name of a parameter of the calibration, or of the sets, for another column of θ | the columns of θ that the report is over, in their order |
| θ for `power_exact`, or for `coverage_exact` with a function that returns sets, in which a parameter of the calibration is at another column. Sets on a grid without names had no names to compare in 0.7.0 | the columns of θ in the order of the calibration |

`axes=` that does not name columns of θ now always raises `ValueError`. In 0.7.0 values that are not integers raised `TypeError`.

### New warnings

| Warning | When |
|---|---|
| `GridWarning` | a pair such as `(-4, 4)` is given in place of a grid. This holds for the grids of sets, p-values and reports, `nuisance_grid`, the θ of `coverage_exact` and `power_exact`, the references of `BFF` and the grid of `hpd_indicators`. The pair is read as two values of θ. Pass `fab.Grid.regular((-4, 4), n)` for the range, or the list `[-4, 4]` for the two values |
| `DataReuseWarning` | held-out θ are float32 copies of the calibration θ |

Independent θ in float32, as PyTorch priors draw them, no longer give a `DataReuseWarning` because some of their values are equal by chance. In float32 the warning now needs more shared values than independent θ have. So it is not given for pairs reused from a calibration set whose float32 θ repeat many values, as with several pairs at each θ.

### Pickles of 0.7.0

A `CoverageReport` pickled by 0.7.0 loads and works, but its `pvalue()` raises, since it does not hold the counts that the test needs. Make the report again with `coverage` or `coverage_exact`. Calibrators, sets, p-values, grids and other reports load and work.

## From 0.6.0 to 0.7.0

Version 0.7.0 is an alpha, like 0.6.0. Most code that ran under 0.6.0 runs unchanged. Critical values change with `"quantile"`, the default method when `levels` is given, and with `"quantile_conformal"`. The other methods change for discrete and infinite statistics alone. A calibrator pickled by 0.6.0 does not load, so fit it again.

### Results that change

**Critical values of `"quantile"` and `"quantile_conformal"`.** The learner is now fitted to normal scores of the statistic (its ranks, mapped to a standard Gaussian). Where the scale of the statistic varies by a factor of 10⁶ over θ, the worst coverage of 90% sets from 10,000 pairs rises from 0.28 to 0.87 with `"quantile"`. Where the scale varies little, the critical values change by a few percent or less.

**An `estimator` of your own for these methods.** Its targets are now normal scores, in place of statistics centered on their median and divided by their interquartile range. A critical value that is linear in θ is a curve on this scale, so give a linear learner features of θ that can follow the curve.

**Infinite statistics.** Where the statistic is infinite with a probability above α, the sets of `"quantile"` and `"pvalue"` now contain θ, and the critical value of `"quantile"` is infinite, as that of `"pvalue"` was. In 0.6.0 these sets excluded θ, and 90% sets covered 0.70 where 30% of the statistics were infinite. If your calibration θ reach outside the support of a posterior, these θ are now in every set. Draw the calibration θ from the support alone. Outside the range of the calibration θ, the sets of `"marginal_conformal"` and `"partition"` now exclude a θ whose statistic is infinite, as the other methods do.

**Discrete statistics.** The critical value lies above a value of the statistic by a tolerance of at most 2⁻¹⁷ of its size, or of the typical size of the statistic if that is larger. A critical value of 3.862944 is now 3.862973. Compare with a tolerance, or call `contains`.

**Observations without a column axis.** After a fit on observations of shape (n, 1), observations of shape (n,) could give wrong or empty sets. They now give the same sets as (n, 1).

**PyTorch models.** A network left in training mode is evaluated in evaluation mode. For dropout that belongs to the statistic, call `torch.nn.functional.dropout(x, p, training=True)`.

**Coverage and power from few pairs.** With fewer than 112 pairs, `fab.coverage` and `fab.power` gave one value for every θ. They now depend on θ from 30 pairs, and below 30 they report the average with a warning. Expected volumes are never negative.

### Input that raises

| Input | What to pass |
|---|---|
| observations of another shape than at `fit`, such as another number of draws | observations with the `event_shape` of the calibration |
| a data frame whose column names differ from those of `fit`, or are in another order | the columns of `fit`, in the same order |
| a `Grid` or `nuisance_grid` that has the name of a column of θ, with other names or another order than the columns it stands for | the names of these columns in their order, or an array |
| complex numbers | real numbers |
| a level within 10⁻¹² of 0 or 1 | a level inside these limits |
| a report with a coverage that is NaN or outside [0, 1], a negative volume, or `lower` above `upper` | corrected values |

### New warnings

Code that turns warnings into errors stops at these. All are subclasses of `fab.FabulousWarning`.

| Warning | When |
|---|---|
| `CalibrationWarning` | the calibration pairs contradict the critical values that `fit` learned from them |
| `CalibrationWarning` | critical values of `"quantile"` are infinite; the other methods warned before |
| `CalibrationWarning` | an `sbi` posterior was built from a likelihood network, whose sets are then longer than they need to be |
| `CalibrationWarning` | every level is below 0.5, as if α had been passed for 1 − α |
| `DiagnosticWarning` | a coverage or power report has fewer than 30 pairs, 1 to 38 refits, or points outside the held-out θ |
| `GridWarning` | a grid is too coarse for the regions of `hpd_indicators` |

### Plots

Plots of sets show the whole grid, and mark an empty set. Coverage over two parameters has a fixed scale of colors, centered on the nominal level. A report of `fab.coverage_exact` is drawn as points with intervals. A second report on one axis takes another color.

### Pickles of 0.6.0

| Object | In 0.7.0 |
|---|---|
| fitted `Calibrator` | does not load, fit it again |
| `ConfidenceSets` and `PValues` of a calibrator | do not load, compute them again |
| example models, and calibrators of their statistics | do not load, construct them again |
| `Grid`, `CoverageReport`, `PowerReport`, `ExpectedCoverageReport` and `NeuralQuantile` | load and work |

The arrays of a loaded or copied `Grid`, `ConfidenceSets` or `PValues` are now read-only. Copy an array before you change it.
