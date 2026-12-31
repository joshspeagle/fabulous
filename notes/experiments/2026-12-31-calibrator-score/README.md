# A score that orders calibration learners (#234)

scikit-learn's searches need a score of a fitted calibrator on held-out pairs (θᵢ, xᵢ). The
pinball loss ρ_{1−α}(g(tᵢ) − g(ĉ_α(θᵢ))) is least in expectation at the exact critical values for
any increasing map g, so g decides only how the errors at different θ are weighted (the formula
is with `cal.score` in `docs/design/spec.md`). On which scale g does the loss order learners as their exact
local coverage error does, and is it comparable between budgets?

## Setup

- **Scales.** The raw statistic; its normal scores Φ⁻¹(F̂(t)) with F̂ of the calibration statistics,
  the scale on which the learners of `"quantile"` are fitted; the same with F̂ of the held-out
  statistics; the ranks F̂(t) of the held-out statistics; and log t, with the 0.1% quantile of t as
  its floor. `"pvalue"` gave infinite critical values at some θ of
  `edge` and `scale`. They count as the largest finite score plus one on the normal scores, as in
  `Calibrator.score`, and as the largest held-out statistic on the raw scale and in the logarithm.
- **Learners** (`run.py --part learners`). 14 calibrators: the default network and three changes of
  its options, four settings of `boosting_quantile`, gradient boosting of depth 2, linear and
  spline quantile regression, `"pvalue"`, `"partition"` and `"marginal_conformal"`. Each is fitted
  to the same 8,000 pairs at the levels 0.68, 0.90 and 0.95, on the four examples and the hard
  cases `scale`, `step` and `edge` of `tests/exact_coverage.py`, and on λ = x² with
  x ~ N(0, 1 + θ) (`proportional`). Five seeds.
- **Budgets** (`run.py --part sizes`). The default network on the first 1,000 to 16,000 of the same
  pairs, on `heteroscedastic`, `scale` and `step`. Five seeds.
- **Narrow laws** (`narrow.py`). t = μ(θ) + σ(θ) z with z ~ χ²₁, μ uniform on (0, 6), and σ = w
  on half of the θ and 1 on the other half. 400,000 pairs, with cutoffs that give an error in one
  half and are exact in the other.
- **Measures.** The rank correlation, over the learners or the budgets of a seed, between the loss
  on 2,000 or 10,000 held-out pairs and the exact error: the mean absolute and root mean square
  error under the proposal, and the largest deficit. Also the mean absolute error of the learner
  that the loss chooses, over that of the best one.

`analyze.py` prints every table, and `analyze.out` holds them. The runs' arrays (160 MB) are not
kept. Commit c479be6 with the changes of this issue, two processes of one thread on a shared
4-core 2.1 GHz Xeon, Python 3.13.18, NumPy 2.6.0, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.16.0.
The spline basis of the one-parameter cases was run with its redundant column, which leaves the
space of its fits unchanged; with two parameters the linear program failed until it was left out.

## Results

Level 0.90 and 10,000 held-out pairs, means over the seeds. Rank correlation with the mean
absolute error:

| Scale | counting | edge | gaussian | heterosc. | heterosc., 2-D | proportional | scale | step |
|---|---|---|---|---|---|---|---|---|
| raw | 0.42 | 0.63 | 0.92 | 0.95 | 0.98 | 0.95 | 0.85 | 0.93 |
| normal scores, calibration | 0.40 | 0.85 | 0.94 | 0.97 | 0.97 | 0.95 | 0.96 | 0.94 |
| normal scores, held-out | 0.42 | 0.84 | 0.94 | 0.98 | 0.97 | 0.95 | 0.95 | 0.94 |
| ranks, held-out | 0.30 | 0.95 | 0.94 | 0.95 | 0.94 | 0.93 | 0.98 | 0.95 |
| logarithm | 0.39 | 0.85 | 0.94 | 0.96 | 0.97 | 0.95 | 0.98 | 0.94 |

With the largest deficit:

| Scale | counting | edge | gaussian | heterosc. | heterosc., 2-D | proportional | scale | step |
|---|---|---|---|---|---|---|---|---|
| raw | −0.17 | 0.54 | 0.82 | 0.91 | 0.85 | 0.82 | 0.82 | 0.46 |
| normal scores, held-out | −0.17 | 0.76 | 0.84 | 0.88 | 0.83 | 0.85 | 0.84 | 0.46 |
| ranks, held-out | −0.16 | 0.80 | 0.83 | 0.84 | 0.76 | 0.83 | 0.81 | 0.45 |

Budgets, rank correlation with the mean absolute error over 1,000 to 16,000 pairs:

| Scale | heteroscedastic | scale | step |
|---|---|---|---|
| normal scores, calibration | −0.32 | 0.12 | 0.12 |
| normal scores, held-out | 0.94 | 1.00 | 0.96 |

- **Among learners fitted to the same pairs**, the scale of the calibration and that of the
  held-out pairs order alike. The raw scale is worse on `scale`: with 2,000 held-out pairs the
  learner that it chooses at 0.90 errs 2.31 times as much as the best, against 1.27.
- **Among budgets**, the scale of the calibration does not order the fits. Its map changes with the
  calibration set. Between sets of 1,000 pairs the loss varies by 0.004 to 0.006 (standard
  deviation), more than the whole gain from 1,000 to 16,000 pairs, 0.001 to 0.003.
- **Rate.** The square of the mean absolute error falls as n^−0.60 on `heteroscedastic`, n^−0.86
  on `scale` and n^−1.07 on `step` (least squares on the logarithms of the five means). What
  remains to be gained is then 1.95, 1.23 and 0.91 times the gain of the last doubling, by
  1/(2^r − 1) for the rate n^−r.
- **Narrow laws hardly count.** Excess loss at 0.90 on normal scores of the held-out pairs, times
  10⁴. From a width of 0.03 on, a coverage of 0.70 on the narrow half scores better than one of
  0.85 on the wide half:

  | w | 1 | 0.3 | 0.1 | 0.03 | 0.01 |
  |---|---|---|---|---|---|
  | 0.70 on the narrow half | 289.3 | 108.7 | 41.1 | 13.7 | 4.9 |
  | 0.85 on the wide half | 30.7 | 32.8 | 32.3 | 32.0 | 31.9 |

- **Ranks** order better on `edge` by the mean absolute error (0.95 against 0.84), and about as well
  as normal scores by the root mean square error (0.89 against 0.91) and on the other continuous
  cases.
- **No scale orders by the largest deficit beside a step**, nor on `counting`. Among
  `counting`'s learners the mean errors are nearly equal, and all sets must cover above the level.
- **What a search gains.** The default network's mean error at 0.90 is 1.02 to 1.69 times that of
  the best of the 14 on the continuous cases. The learner chosen on normal scores of 10,000 held-out
  pairs has 1.00 to 1.29 times it, and with 2,000 pairs 1.15 to 1.46 times.
