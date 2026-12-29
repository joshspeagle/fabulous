# The accuracy of `"pvalue"` with two calibration parameters (#104)

A calibrator without `levels` uses `"pvalue"`. With 10,000 pairs, the worst deficit of its
90% sets on `heteroscedastic_2d` is 0.086 against 0.043 for `"quantile"`
(`tests/recorded_coverage/`), while in one dimension the two are close. Under the maximum
over a nuisance, a second calibration parameter, its worst coverage was also lower. Does a
neighborhood of the cutoffs that grows with the dimension p of the calibration parameters,
or a wider network in θ, close the gap?

The sections up to "Results", all but part 6 of the diagnosis, were written before any fit,
except seven fits with seed 1000 that measured times alone.

## The two changes

- **The neighborhood.** Each pair's five cutoffs are statistics of its k = 50 nearest
  neighbors in θ (spec S13). With n pairs, a neighborhood has a width in θ that grows as
  (k/n)^(1/p). The neighbors of a pair share its cutoffs, so the fit in a region sees a
  number of distinct cutoffs that is set by k and the overlap of neighborhoods, and a larger
  k spreads each cutoff over more values of θ. The label's mean is exactly G(τ ∣ θ) for any
  law of the cutoffs, so this change can alter the variance of the fit and its approximation
  error, and adds no bias to the labels. The two values double and quadruple the width in
  θ for p = 2: `k200`, k = 50 · 4^(p − 1), and `k800`, k = 50 · 16^(p − 1).
- **The width of the θ layers.** A unit of the first tanh layer is a function of one linear
  combination of θ. To resolve features of a fixed size along each of p axes takes a number
  of such units that grows with p. The network has two layers of 64 at every p. The two
  values are `w128`, layers of 64 · 2^(p − 1), and `w256`, layers of 64 · 4^(p − 1).
- **`both`** combines, of each change, the value with the lower mean worst deficit at 0.90
  over the three decisive cases.

At p = 1 each rule gives k = 50 and layers of 64, so the results in one dimension keep every
bit.

## Diagnosis

`diagnose.py`, on `heteroscedastic_2d` with 10,000 pairs, at the level 0.90, with seeds 100
and above, which the decision does not use. The coverage C(θ) is exact, on the 30 × 30 grid
of `tests/exact_coverage.py`.

1. **Bias and variance.** 20 calibration sets, with `"pvalue"` and with `"quantile"`. The
   mean of 0.90 − C(θ) over the sets is the bias at θ, and the standard deviation is the
   spread. The worst θ of each fit is counted in three regions: the edge, where some
   |θₖ| > 4.5; the kink, where some |θₖ| < 0.5 (the noise 0.3 + 0.2|θₖ| has a kink at 0)
   and the point is not in the edge; and the rest.
2. **Calibration set or learner.** One calibration set and 10 seeds of the learner and its
   cutoffs. If this spread is close to that of part 1, the learner is its source.
3. **Exact labels.** The labels 1{tᵢ ≥ τ} are replaced by their means G(τ ∣ θᵢ), for 5
   sets. The error that remains is that of the network and its training.
4. **30 times the pairs.** 300,000 pairs, 2 sets, where the variance is a small part.
5. **The length of the training.** The fit runs at most 40 epochs and stops after 5 without
   improvement. The sets of part 1, with at most 200 epochs, and the exact labels of
   part 3 with 200 epochs.

6. **The path of the training.** Added after parts 1 to 5 had run, because with exact labels
   the bias at the corners is a third of that with real ones, and part 5 showed that the
   limit of 40 epochs is not what stops the fits. `trajectory.py` trains on real labels
   without stopping, for 200 epochs on 10,000 pairs (5 sets) and for 60 epochs on 300,000
   (1 set), and records after each epoch the worst deficit, the held-out loss, and the
   epoch at which the present rule stops. If the early stop leaves the fit short, the
   worst deficit keeps falling after it.

A wider network can address an error that remains in part 3. A larger neighborhood can
address the variance. If part 5 or part 6 alone meets the criterion below on the diagnostic seeds, the
cause is the length of the training, a simpler one than either change. The round then stops
there and reports it.

## Decision

`run.py`, seeds 0 to 9, in pairs: the variants and `"quantile"` share the calibration pairs.
The number for each fit is the worst deficit, 0.90 minus the lowest exact coverage over a
grid of the parameters. The decisive cases are:

| Case | pairs | why |
|---|---|---|
| `heteroscedastic_2d` | 10,000 | the size of the recorded values |
| `nuisance` | 20,000 | `OnOff` under the maximum over ν, a discrete statistic |
| `smooth_nuisance` | 20,000 | the model of the guide on nuisances, whose statistic is continuous, so that single atoms do not set the worst deficit |

20,000 is the number of pairs that the budget warning asks for with two parameters at 0.90.
`smooth_nuisance` has X ∣ θ, ν ~ N(θ, σ(ν)²), σ(ν) = 1 + 0.5 cos(π(ν − 0.3)), θ in [−5, 5],
ν in [−1, 1], λ = (x − θ)² and the maximum over 9 values of ν.

**A variant passes when all of these hold.**

1. On each decisive case, its mean worst deficit at 0.90 exceeds that of `"quantile"` by at
   most the standard deviation of `"quantile"` over the ten seeds (0.011 in the record on
   `heteroscedastic_2d`). This is the issue's criterion. The recorded gap is 0.043, and with
   seed standard deviations of 0.019 and 0.011 the standard error of a difference of ten
   seeds is at most 0.007, so the design tells the recorded gap from the bound.
2. At 0.68 and 0.95, its mean worst deficit on each decisive case exceeds the present one by
   at most two standard errors of the paired difference. `"pvalue"` serves every level, so a
   gain at 0.90 must not be paid for elsewhere.
3. In one dimension nothing changes: the rules give the present settings there. A test
   checks it.
4. Its median time of a fit is at most that of `"quantile"` at three levels. Above it, a user
   would do better to give `levels`.

**What follows.** If a variant passes, the one with the lowest cost becomes the default at
p ≥ 2, after 5 seeds at 2,000 and 50,000 pairs on `heteroscedastic_2d` show no loss against
the present default beyond two paired standard errors. If none passes, the default stays, and
the documentation recommends `levels` for two or more calibration parameters. No further
variant is tried in this round.

## Results

298 fits at commit f47e75f, two at a time with one thread each on a 4-core 2.3 GHz Xeon. Python 3.13.18, NumPy 2.6.0, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch
2.16.0. `"quantile"` is the method of that commit, which fits the statistics on one scale for
every θ. `diagnosis.out` and `analyze.out` hold every number below and those left out here.
Times are CPU seconds of a fit and vary with the load.

### Diagnosis

| Fits, level 0.90 | sets | worst deficit (sd) | bias, rms over θ | spread, rms over θ |
|---|---|---|---|---|
| `"quantile"` | 20 | 0.048 (0.010) | 0.0065 | 0.0130 |
| `"pvalue"` | 20 | 0.082 (0.019) | 0.0218 | 0.0179 |
| one set, 10 seeds of the learner | 1 | 0.078 (0.015) | 0.0250 | 0.0139 |
| at most 200 epochs | 20 | 0.083 (0.019) | 0.0216 | 0.0182 |
| exact labels | 5 | 0.022 (0.002) | 0.0090 | 0.0038 |
| exact labels, at most 200 epochs | 5 | 0.012 (0.002) | 0.0021 | 0.0020 |
| 300,000 pairs | 2 | 0.046 (0.004) | 0.0091 | 0.0065 |

- **The excess is at the edge of the proposal.** The worst point of `"pvalue"` lies within
  0.5 of the boundary in 20 of 20 fits, for `"quantile"` in 7. More than 0.5 inside the
  range, the worst deficits are 0.047 and 0.046, equal within their error.
- **It is mostly bias.** The mean coverage over the 20 sets is 0.841 at the worst corner, a
  bias of 0.059 beside the mean worst deficit of 0.082, and 0.849 on average over the four
  corners, a bias of 0.051. The fitted cutoffs are too small at the edge,
  where the statistic's scale is largest, and too large near θₖ = 0, where it is smallest.
- **The network can represent the law.** With exact labels the same network and cutoffs give
  0.022 in 40 epochs, below `"quantile"`. A mean bias of 0.0145 remains at the four corners,
  between a quarter and a third of that with real labels.
- **The learner's seed matters about as much as the calibration set**, with a spread of
  0.0139 for one set against 0.0179 over sets.
- **The limit of 40 epochs is not the cause.** With 200 the deficit is the same, because the
  held-out loss stops most fits earlier.

**Without early stopping** (part 6, 5 sets) the mean worst deficit is 0.091 at the epochs that
the rule keeps, 5 to 40. It falls to 0.069 at 40 epochs and rises to 0.101 at 200, while the
mean deficit at the corners falls from 0.056 to 0.026. The held-out loss changes by 0.001
between the kept epoch and epoch 40, too little to show the error at the corners. From the
kept epoch to epoch 40, the worst deficit falls by 0.022 ± 0.009 and the mean deficit at the
corners by 0.027 ± 0.013 (mean and standard error over the five sets). So at 10,000 pairs the
early stop explains part of the bias at the edge, and longer training trades it for variance.
The least of these means, 0.069, is above the criterion's 0.057 on these seeds (0.048 + 0.010
before rounding), so the training's length alone does not close the gap, and the round went on.

With 300,000 pairs (1 set) the deficit at the corners does not fall without the stop. It is 0.0264
at the kept epoch, 18, and 0.0256 at epoch 60. The part of the bias that neither the stop nor
the error with exact labels accounts for is unexplained.

The diagnosis therefore predicts little from either change. The network's width does not limit
the fit, and the larger part of the deficit is a bias, which a larger neighborhood is not
expected to remove.

### Decision

The mean worst deficit of 90% sets over ten seeds, its excess over `"quantile"`, and the median
time of a fit:

| Variant | `heteroscedastic_2d` | excess (bound 0.010) | `nuisance` | excess (bound 0.012) | `smooth_nuisance` | excess (bound 0.007) | time at 10,000 pairs |
|---|---|---|---|---|---|---|---|
| `"quantile"` | 0.042 | | 0.022 | | 0.009 | | 12.3 s |
| present | 0.088 | +0.046 | 0.045 | +0.023 | 0.011 | +0.001 | 4.4 s |
| `k200` | 0.086 | +0.044 | 0.052 | +0.030 | 0.011 | +0.002 | 4.9 s |
| `k800` | 0.085 | +0.044 | 0.057 | +0.035 | 0.013 | +0.004 | 5.3 s |
| `w128` | 0.092 | +0.051 | 0.037 | +0.015 | 0.013 | +0.004 | 5.9 s |
| `w256` | 0.091 | +0.049 | 0.044 | +0.022 | 0.012 | +0.003 | 7.1 s |
| `both` (`k200`, `w128`) | 0.092 | +0.050 | 0.054 | +0.032 | 0.014 | +0.005 | 4.1 s |

**No variant passes.** Each fails criterion 1 on `heteroscedastic_2d` by more than 0.03 and on
`nuisance`. The mean worst deficits that criterion 1 allows are 0.051 on `heteroscedastic_2d`,
0.035 on `nuisance` and 0.016 on `smooth_nuisance`. On `heteroscedastic_2d` no variant differs
from the present setting at 0.90 by more than 1.1 paired standard errors. On `nuisance` the
larger neighborhoods raise the deficit at 0.95 by 0.010 and 0.011, 2.7 paired standard errors or more, and `w128` comes nearest to the bound,
at 1.5 times the cost of a fit. On `smooth_nuisance` the present setting already meets the
bound, so that case separates nothing.

Some variants also fail two other criteria:

- Criterion 2, no loss at 0.68 and 0.95: `w256` at 0.68 on `heteroscedastic_2d` and
  `smooth_nuisance`; `k200` and `k800` at 0.95 on `nuisance`; `both` at 0.95 on `nuisance` and
  `smooth_nuisance`.
- Criterion 4, the time of a fit: `w128` on `nuisance`, and `w256` on `nuisance` and
  `smooth_nuisance`.

By the rule above, the default stays, and the documentation recommends `levels` for two or more
calibration parameters. The follow-up runs at 2,000 and 50,000 pairs were for a variant that
passes, so they did not run.

### Addition: `"quantile"` on normal scores

After this round `"quantile"` changed its target to the normal scores of the statistics (#202).
Its fits were repeated with that change applied to commit f47e75f, on the 20 sets of part 1 and
on the ten seeds of the two nuisance cases. `"pvalue"` is the same in both versions, so its
fits above still hold. Both methods were also fitted on 20,000 pairs of `heteroscedastic_2d`,
with seeds 100 to 109. The lowest coverage of 90% sets, mean over sets, and the paired difference
with its standard error (`normal_scores.out`):

| Case | sets | `"quantile"` | `"pvalue"` | difference |
|---|---|---|---|---|
| `heteroscedastic_2d`, 10,000 pairs | 20 | 0.861 | 0.818 | 0.043 ± 0.006 |
| more than 0.5 inside the range | 20 | 0.862 | 0.853 | 0.009 ± 0.003 |
| `heteroscedastic_2d`, 20,000 pairs | 10 | 0.872 | 0.829 | 0.044 ± 0.004 |
| more than 0.5 inside the range | 10 | 0.873 | 0.858 | 0.014 ± 0.004 |
| `nuisance`, 20,000 pairs | 10 | 0.884 | 0.855 | 0.030 ± 0.005 |
| `smooth_nuisance`, 20,000 pairs | 10 | 0.888 | 0.889 | −0.001 ± 0.002 |

- The difference on `heteroscedastic_2d` is still mostly at the edge, and twice the pairs do not
  reduce it.
- On `nuisance` `"quantile"` errs less, and on `smooth_nuisance` the two methods agree.

The commands, from the repository root, with #202 in `src`:

```bash
export OMP_NUM_THREADS=1 PYTHONPATH=src:.
folder=notes/experiments/2026-12-29-pvalue-dimension
python $folder/diagnose.py --parts quantile quantile_20k pvalue_20k --output normal_scores.jsonl
python $folder/run.py --variants quantile --names nuisance smooth_nuisance --sizes 20000 \
    --output normal_scores_nuisance.jsonl
```

### What this does not settle

- Three or more parameters were not measured. The recommendation there extends the finding for
  two.
- The seeds and the examples do not show whether a different rule for the stop, together with a
  lower variance (an average of several fits, for example), would reach the bound. Part 6
  suggests it as the next experiment. The bias at the corners that remains with 300,000 pairs
  has another cause, which is not known.
- The issue's figures under the maximum, 0.846 against 0.873, name no example. The two cases
  here give 0.855 against 0.878 on `nuisance` and 0.889 against 0.891 on `smooth_nuisance`.
