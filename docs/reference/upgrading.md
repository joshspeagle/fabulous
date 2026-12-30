# Upgrade to 0.7.0

Version 0.7.0 is an alpha, like 0.6.0. Most code that ran under 0.6.0 runs unchanged, and gives other critical values. Fit every calibrator again, because a calibrator pickled by 0.6.0 does not load. The [changelog](changelog.md) lists the new functions and arguments.

## Results that change

**Critical values of `"quantile"` and `"quantile_conformal"`.** The learner is now fitted to normal scores of the statistic (its ranks, mapped to a standard Gaussian). Where the scale of the statistic varies by a factor of 10⁶ over θ, the worst coverage of 90% sets from 10,000 pairs rises from 0.28 to 0.87 with `"quantile"`. A statistic whose scale varies little changes little. For a Gaussian mean, one critical value went from 1.902 to 1.904.

**An `estimator` of your own for these methods.** Its targets are now normal scores, about half of them negative. Do not take their logarithm. A critical value that is linear in θ is a curve on this scale, so give a linear learner features of θ that can follow the curve.

**Infinite statistics.** Where the statistic is infinite with a probability above α, the critical value of `"quantile"` and `"pvalue"` is now infinite and the sets contain θ. In 0.6.0 they excluded it, and 90% sets covered 0.69 where 30% of the statistics were infinite. If your calibration θ reach outside the support of a posterior, these θ are now in every set. Draw the calibration θ from the support alone.

**Discrete statistics.** The critical value lies above the value of the statistic by a relative tolerance of at most 2⁻¹⁷, so 3.862944 is now 3.862973. Compare with a tolerance, or call `contains`.

**PyTorch models.** A network left in training mode is evaluated in evaluation mode. For dropout that belongs to the statistic, call `torch.nn.functional.dropout(x, p, training=True)`.

**Coverage and power from few pairs.** With fewer than 112 pairs, `fab.coverage` and `fab.power` gave one value for every θ. They now depend on θ from 30 pairs, and below 30 they report the average with a warning.

## Input that raises

| Input | What to pass |
|---|---|
| observations of another shape than at `fit`, such as another number of draws | observations with the `event_shape` of the calibration |
| a data frame whose column names differ from those of `fit`, or are in another order | the columns of `fit`, in the same order |
| a `nuisance_grid` whose names are not those of the nuisance columns of θ in their order | the names of these columns, or an array |
| complex numbers | real numbers |
| a level within 10⁻¹² of 0 or 1 | a level inside these limits |
| a report with a coverage outside [0, 1], a negative volume, or `lower` above `upper` | corrected values |

## New warnings

Code that turns warnings into errors stops at these. All are subclasses of `fab.FabulousWarning`.

| Warning | When |
|---|---|
| `CalibrationWarning` | the calibration pairs contradict the critical values that `fit` learned from them |
| `CalibrationWarning` | critical values are infinite |
| `CalibrationWarning` | an `sbi` posterior was built from a likelihood network, whose sets are then longer than they need to be |
| `CalibrationWarning` | every level is below 0.5, as if α had been passed for 1 − α |
| `DiagnosticWarning` | a coverage or power report has fewer than 30 pairs, 1 to 38 refits, or points outside the held-out θ |
| `GridWarning` | a grid is too coarse for the regions of `hpd_indicators` |

## Plots

Plots of sets show the whole grid, and mark an empty set. Coverage over two parameters has a fixed scale of colors, centered on the nominal level. A report of `fab.coverage_exact` is drawn as points with intervals. A second report on one axis takes another color.

## Pickles of 0.6.0

| Object | In 0.7.0 |
|---|---|
| fitted `Calibrator` | does not load, fit it again |
| `ConfidenceSets` and `PValues` of a calibrator | do not load, compute them again |
| example models, and calibrators of their statistics | do not load, construct them again |
| `Grid`, `CoverageReport`, `PowerReport`, `ExpectedCoverageReport` and `NeuralQuantile` | load and work |

The arrays of a loaded or copied grid or result are now read-only. Copy an array before you change it.
