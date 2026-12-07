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
  seeds 0 to 4, at the levels 0.68, 0.9 and 0.95: the worst deficit over θ, the mean
  coverage minus the level, and the CPU seconds of the fit and evaluation
  (`coverage.jsonl`, `coverage_folds.jsonl`). Every variant sees the same data at a seed,
  so differences between variants are paired over the five seeds.
- **Spread** (`experiment.py spread`). On fixed data (10,000 pairs, data seed 0), five
  fits of each network that differ only in their seed; at each θ of the grid and each
  level, the coverage C(θ) from the exact law, its standard deviation over the fits and
  the mean of C − level, averaged over θ with prior weights (`spread.jsonl`).
- `analyze.py` writes the tables of `analyze.out`, from which every figure below comes.

Machine: 4 CPUs, `OMP_NUM_THREADS=1`, one PyTorch thread per fit, four fits at a time.
Python 3.13.18, PyTorch 2.15.0+cpu, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, at
commit ac5e068 plus this directory.

## Results

**Spread.** The standard deviation of the coverage over five initializations, at the
levels 0.68, 0.9 and 0.95:

| Example | reference | ema_warmup |
|---|---|---|
| gaussian | 0.0102, 0.0058, 0.0022 | 0.0027, 0.0020, 0.0019 |
| heteroscedastic | 0.0104, 0.0114, 0.0063 | 0.0040, 0.0027, 0.0015 |

The averaging divides the fit-to-fit spread by 2.6 to 4.2 in five of the six cells, and
by 1.1 at level 0.95 on the Gaussian, where it was already smallest. Its mean bias is
smaller in magnitude in all six cells.

**Worst deficits.** Averaged over the 36 cells (4 examples × 3 sizes × 3 levels), each
network's mean worst deficit as a share of boosting's in the same cell is 0.51 for the
reference, 0.44 for `ema_warmup` and 0.40 for `fold_average`: both networks roughly
halve boosting's worst deficit, at every size and on every example.

Paired differences of the worst deficit over the five seeds:

| Comparison | Lower in | Higher in | Lower by > 2 standard errors | Higher by > 2 | Mean difference |
|---|---|---|---|---|---|
| ema_warmup − reference | 23 of 36 | 13 | 2 | 1 | −0.004 |
| fold_average − ema_warmup | 27 of 36 | 6 | 7 | 1 | −0.0035 |

- `ema_warmup` against the reference: the differences are mostly within two standard
  errors, in both directions. The clearest gains are at 50,000 pairs at level 0.9
  (−0.008 ± 0.004 on the Gaussian, −0.013 ± 0.002 on the heteroscedastic model). The
  one cell that is worse by more than two standard errors is `counting` at 50,000 pairs,
  level 0.95, by 0.0026 ± 0.0011.
- `fold_average` against `ema_warmup`: lower in three cells of four, by 0.0035 on
  average. The largest gains are on `heteroscedastic_2d`: −0.020, −0.024 and −0.014 at
  2,000 pairs (standard errors 0.011, 0.008, 0.006) and −0.013, −0.005, −0.007 at 50,000.
  It is higher on `counting` at 2,000 pairs, level 0.9, by 0.017 ± 0.011, and at 10,000
  pairs on the Gaussian, level 0.95, by 0.001 ± 0.0003.

**Cost.** Median CPU seconds of one fit and its evaluation, per level set: the reference
5 to 6, 28 to 31 and 144 to 150 at 2,000, 10,000 and 50,000 pairs; `ema_warmup` 1.08
to 1.25 times the reference in the same cell; `fold_average` 3.1 to 3.9 times
`ema_warmup` (22 to 23, 112 to 114 and 574 to 634 s). Boosting takes at most 1.4 s.

## What this says

- **DECISIONS #69.** The averaged network keeps the network's halving of boosting's
  worst deficits, with a smaller fit-to-fit spread and a small further gain in the worst
  deficits, for 8 to 25% more time. It is the network to make the default of
  `"quantile"`, as ruled.
- **DECISIONS #73.** Five fold fits lower the worst deficits a little further, by about
  0.0035 on average and by at most about 0.02, at 3.1 to 3.9 times the cost. By the
  ruling's terms that is "helps a little", so cross-fitted averaging is an option of
  `"quantile"`, not its default. Its largest gains are on the two-parameter example and
  at the smallest budget, where a user with time to spare would choose it.
