# Weight averaging for the quantile network (DECISIONS #69, #73; #147)

Josh ruled that `NeuralQuantile` becomes the default learner of `"quantile"`, given the
weight averaging of the `"pvalue"` network (DECISIONS #68) and measured the same way
(DECISIONS #69). He then ruled that averaging fits on several folds is acceptable for
`"quantile"`, which has no finite-sample guarantee to give up, but only if the averaged
single network leaves a gap: the default if it lowers the worst deficits a lot, an option
if it helps a little, nothing if it does not help (DECISIONS #73). This experiment
measures both.

## Setup

- **The variants** (`experiment.py`, `averaged.py`), fixed before their runs and not
  tuned:

  | Variant | Learner |
  |---|---|
  | boosting | the package's default of `"quantile"`, histogram gradient boosting |
  | reference | the package's `NeuralQuantile` |
  | ema_warmup | `AveragedQuantile`: `NeuralQuantile` with an exponential moving average of its weights, decay min(0.99, (1 + t)/(10 + t)) at step t, as `"pvalue"`'s network |
  | fold_average | `FoldAveraged`: the mean of the predictions of five `ema_warmup` fits, each on four of five random folds |

  `fold_average` was added after the first three had started (commit 7aeb8d5), declared
  before its own run, to answer DECISIONS #73; nothing else changed.
- **Coverage** (`experiment.py coverage`, `experiment.py folds`). The exact coverage by
  `tests/exact_coverage.py` on its four examples at 2,000, 10,000 and 50,000 pairs and
  seeds 0 to 4, at the levels 0.68, 0.9 and 0.95: the worst deficit, the level minus the
  smallest coverage over the grid of θ, unclipped, so negative where every θ over-covers
  (ten `counting` runs at level 0.68, by about 0.005); the mean
  coverage minus the level, and the CPU seconds of the fit and evaluation
  (`coverage.jsonl`, `coverage_folds.jsonl`). Every variant sees the same data at a seed,
  so differences between variants are paired over the five seeds.
- **Spread** (`experiment.py spread`). On fixed data (10,000 pairs, data seed 0), five
  fits of each network that differ only in their seed; at each θ of the grid and each
  level, the coverage C(θ) from the exact law, its standard deviation over the fits and
  the mean of C − level, averaged over θ with prior weights (`spread.jsonl`).
- `analyze.py` writes `analyze.out`: the tables and every summary below (ratios, counts,
  mean differences, cost ratios, spread ratios).

Machine: 4 CPUs, `OMP_NUM_THREADS=1`, one PyTorch thread per fit, four fits at a time.
Python 3.13.18, PyTorch 2.15.0+cpu, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, at
commit ac5e068 plus this directory.

## Results

**Spread.** The standard deviation of the coverage over five initializations, at the
levels 0.68, 0.9 and 0.95:

| Example | reference | ema_warmup | ratio |
|---|---|---|---|
| gaussian | 0.0102, 0.0058, 0.0022 | 0.0027, 0.0020, 0.0019 | 3.86, 2.92, 1.14 |
| heteroscedastic | 0.0104, 0.0114, 0.0063 | 0.0040, 0.0027, 0.0015 | 2.63, 4.22, 4.10 |

Each standard deviation comes from five fits, so it has a relative standard error of
about 1/√(2 · 4) ≈ 0.35, and a ratio of two of them is uncertain by a factor of about
1.6 either way. A ratio of 1.14 is therefore no evidence of a difference; ratios of 2.6
to 4.2 in five cells of six are. The averaged network's mean bias is smaller in
magnitude in all six cells.

**Worst deficits against boosting.** Each network's mean worst deficit over the seeds,
as a share of boosting's in the same cell, averaged over cells:

| Variant | All 36 cells | gaussian | heteroscedastic | heteroscedastic_2d | counting |
|---|---|---|---|---|---|
| reference | 0.499 | 0.343 | 0.458 | 0.478 | 0.715 |
| ema_warmup | 0.431 | 0.281 | 0.362 | 0.448 | 0.632 |
| fold_average | 0.397 | 0.264 | 0.300 | 0.368 | 0.658 |

The networks roughly halve boosting's worst deficit on the three continuous examples,
and lower it by about a third on the discrete `counting`, where boosting is better in a
few cells: the reference at 50,000 pairs at level 0.9, `ema_warmup` at 10,000 pairs at
0.9, and `fold_average` at those two cells and at 50,000 pairs at 0.95.

**Paired differences** of the worst deficit over the five seeds, over the 36 cells:

| Comparison | Lower | Higher | Tied | Lower by > 2 standard errors | Higher by > 2 | Mean |
|---|---|---|---|---|---|---|
| ema_warmup − reference | 23 | 13 | 0 | 2 | 1 | −0.0040 |
| fold_average − ema_warmup | 27 | 6 | 3 | 7 | 1 | −0.0035 |

- `ema_warmup` against the reference: the differences are mostly within two standard
  errors, in both directions, with a mean of −0.0040. The clearest gains are at 50,000
  pairs at level 0.9 (−0.008 ± 0.004 on the Gaussian, −0.013 ± 0.002 on the
  heteroscedastic model); the one cell higher by more than two standard errors is
  `counting` at 50,000 pairs, level 0.95, by 0.0026 ± 0.0011.
- `fold_average` against `ema_warmup`: lower in three cells of four, and lower by more
  than two standard errors in 7 of 36. The largest gains are on `heteroscedastic_2d`:
  −0.020, −0.024 and −0.014 at 2,000 pairs (standard errors 0.011, 0.008, 0.006) and
  −0.013, −0.005, −0.007 at 50,000. The one cell higher by more than two standard errors
  is the Gaussian at 10,000 pairs, level 0.95, by 0.0010 ± 0.0003. The largest increase,
  `counting` at 2,000 pairs at level 0.9, 0.017 ± 0.011, is within two standard errors.
  The three ties are `counting` cells, whose statistic is discrete.

**Cost.** Median CPU seconds of one fit and its evaluation: the reference 5.2 to 5.7,
27.7 to 31.2 and 144 to 150 at 2,000, 10,000 and 50,000 pairs; `ema_warmup` 1.08 to 1.26
times the reference in the same cell; `fold_average` 3.13 to 3.93 times `ema_warmup`.
Boosting's median is at most 1.4 s.

## What this says

- **DECISIONS #69.** The averaged network keeps the network's gain over boosting, and
  divides its fit-to-fit spread by 2.6 to 4.2 where that spread is measurable, for 8 to
  26% more time. Its worst deficits are lower than the unaveraged network's on average,
  by 0.004, but mostly within two standard errors; the spread is the reason to average.
  It is the network to make the default of `"quantile"`, as ruled.
- **DECISIONS #73.** Five fold fits lower the worst deficit by a further 0.0035 on
  average, at 3.1 to 3.9 times the cost. The ruling names no threshold between "a lot"
  and "a little"; the yardstick here is the gain the default switch itself brings. The
  networks take boosting's worst deficit to 0.43 of its value; the fold fits take it to
  0.40, a further 8% of what remains, against the 50% the switch removes; and in 31 of
  36 cells the mean difference is smaller than the standard deviation of `ema_warmup`'s
  worst deficit over the seeds, so it is smaller than the variation from one
  calibration set to the next. **The
  recommendation for Josh to confirm** is that this is "helps a little", so cross-fitted
  averaging is an option of `"quantile"`, not its default. Its gains are largest on the
  two-parameter example, at 2,000 and 50,000 pairs.
