# Cross-fitted conformalized quantile regression (Q-23, #107)

Split CQR (`../2026-12-06-cqr/`) fits the quantile learner on half the pairs and shifts
it by a conformal quantile of scores on the other half. It holds the mean coverage at
the level in finite samples but does not lower the local deficits of `"quantile"`, as an
inference because its shape comes from half the data. Josh ruled that CQR enters the API
as a comparison, after a cross-fitted experiment (DECISIONS #66). This is that
experiment: three ways of using all the pairs for the shape.

## The variants

Each uses the one-sided score sᵢ = tᵢ − q̂_α(θᵢ), since the sets are
{θ : λ(x; θ) ≤ ĉ_α(θ)} (`crossfit.py`):

- **`cqr_swap`.** Split CQR twice with the halves swapped, A fits and B shifts, then B
  fits and A shifts, and the two shifted cutoffs averaged. This is the variant the split
  experiment's README proposed. Each of the two has split CQR's marginal guarantee; their
  average, as an inference, has at least 1 − 2α, since a point outside the average's set
  is outside at least one of the two.
- **`cqr_cv`.** CV+ of Barber, Candès, Ramdas and Tibshirani, "Predictive inference with
  the jackknife+", arXiv:1905.02928v3, Eq. 11, on the one-sided score. With K = 5 folds,
  q̂₋ₖ is fitted without fold k, sᵢ = tᵢ − q̂₋ₖ₍ᵢ₎(θᵢ), and ĉ_α(θ) is the
  ⌈(1 − α)(n + 1)⌉-th smallest of q̂₋ₖ₍ᵢ₎(θ) + sᵢ over all n pairs. Their Theorem 4
  bounds the two-sided interval's coverage below by 1 − 2α − √(2/n) under
  exchangeability and a symmetric fitting algorithm. Their Appendix A defines the
  asymmetric CV+ on signed residuals and states that "all of the coverage guarantees
  that we have proved for the various symmetric methods, hold also for their asymmetric
  counterparts", bounding each tail separately; the one-sided cutoff here is that
  construction with all of α in the upper tail.
- **`cqr_full`.** q̂_α fitted on all n pairs and shifted by the ⌈(1 − α)(n + 1)⌉-th
  smallest of the same out-of-fold scores. It has no finite-sample guarantee: its scores
  are not those of the fit it shifts.

Round 2 added two controls, fixed before they ran, after an independent verifier found
that round 1 could not tell why `cqr_cv` gains:

- **`quantile_bag`** (`crossfit.py`): the mean of `cqr_cv`'s five fits q̂₋ₖ(θ), the same
  fits from the same draws, with no conformal shift. It isolates the averaging.
- **`quantile_matched`** (`control.py`, continuous examples only): `"quantile"` refitted
  from its recorded draws, with each level's cutoffs moved by the one constant that makes
  its mean coverage equal `cqr_cv`'s on the same seed. It isolates the conservatism.

They are compared with `"quantile"` on all n pairs, `quantile_half` (the uncorrected
fit on half A) and split `cqr`, whose records are in `../2026-12-06-cqr/run.jsonl`.

**Fixed before the run, not tuned:** K = 5, the default learner of `"quantile"`, and
everything the split experiment fixed: the four exact examples, n = 2,000, 10,000 and
50,000, seeds 0 to 4, and θ and x drawn from `np.random.default_rng([seed, n])`. Each
seed's pairs are the same across all variants of both experiments, so differences
between variants are paired by seed. Each variant draws its permutation of the pairs
first from the same generator state, so they share it: `cqr_swap`'s first half is
`cqr`'s, and `cqr_cv`, `cqr_full` and `quantile_bag` share their folds and fold fits.

**What is measured**, as in the split experiment: the worst deficit max over θ of
(level − C(θ)) and the proposal-weighted mean coverage minus the level, at 0.68, 0.90
and 0.95, from the exact law of the statistic. `analyze.out` holds every table.

**Setup.** 180 fits, four at a time on 4 CPUs, one thread each (`OMP_NUM_THREADS=1`).
Python 3.13.18, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, at commit a64332e plus
this directory.

**Limits carried over.** On "counting" the cutoffs are not projected onto the
statistic's values, so those rows do not compare with the package's results there. On
"heteroscedastic_2d" the grid measures mean coverage with an error, so that example is
left out of the counts below the band (`../2026-12-06-cqr/README.md`).

## Results

**Worst deficit at 0.90**, mean over five seeds (seed sd in `analyze.out`):

| Example | n | quantile | cqr | cqr_swap | cqr_cv | cqr_full |
|---|---|---|---|---|---|---|
| gaussian | 2,000 | 0.117 | 0.088 | 0.055 | 0.057 | 0.088 |
| gaussian | 10,000 | 0.072 | 0.081 | 0.066 | 0.049 | 0.056 |
| gaussian | 50,000 | 0.039 | 0.043 | 0.035 | 0.031 | 0.037 |
| heteroscedastic | 2,000 | 0.127 | 0.124 | 0.095 | 0.100 | 0.122 |
| heteroscedastic | 10,000 | 0.074 | 0.100 | 0.072 | 0.061 | 0.073 |
| heteroscedastic | 50,000 | 0.039 | 0.061 | 0.035 | 0.028 | 0.038 |
| heteroscedastic_2d | 2,000 | 0.226 | 0.199 | 0.138 | 0.156 | 0.207 |
| heteroscedastic_2d | 10,000 | 0.111 | 0.159 | 0.108 | 0.090 | 0.105 |
| heteroscedastic_2d | 50,000 | 0.072 | 0.074 | 0.052 | 0.051 | 0.061 |

**Paired differences from `"quantile"`** in the worst deficit, on the three continuous
examples, mean (standard error) over the five seeds. At 0.90:

| Example | n | cqr | cqr_swap | cqr_cv | cqr_full |
|---|---|---|---|---|---|
| gaussian | 2,000 | −0.029 (0.026) | −0.062 (0.017) | −0.060 (0.017) | −0.029 (0.019) |
| gaussian | 10,000 | +0.009 (0.010) | −0.006 (0.009) | −0.023 (0.003) | −0.016 (0.006) |
| gaussian | 50,000 | +0.004 (0.002) | −0.004 (0.005) | −0.007 (0.005) | −0.001 (0.004) |
| heteroscedastic | 2,000 | −0.003 (0.011) | −0.032 (0.016) | −0.027 (0.012) | −0.005 (0.010) |
| heteroscedastic | 10,000 | +0.025 (0.016) | −0.002 (0.008) | −0.013 (0.013) | −0.001 (0.007) |
| heteroscedastic | 50,000 | +0.023 (0.008) | −0.004 (0.006) | −0.010 (0.007) | −0.000 (0.006) |
| heteroscedastic_2d | 2,000 | −0.027 (0.016) | −0.088 (0.020) | −0.071 (0.023) | −0.019 (0.007) |
| heteroscedastic_2d | 10,000 | +0.048 (0.020) | −0.003 (0.010) | −0.021 (0.013) | −0.006 (0.008) |
| heteroscedastic_2d | 50,000 | +0.003 (0.011) | −0.020 (0.008) | −0.021 (0.004) | −0.010 (0.008) |

Over the 27 cells of the three levels, three continuous examples and three sizes
(`analyze.out` has the tables at 0.68 and 0.95):

- **`cqr_cv`** is lower than `"quantile"` in 26, by more than two standard errors in 15.
  The exception is the Gaussian at 50,000 pairs and 0.68, higher by 0.008 (0.004), which
  is itself more than two standard errors.
- **`cqr_swap`** is lower in 25, by more than two standard errors in 14, and higher by
  more than two in none.
- **`cqr_full`** is lower in 22 but by more than two standard errors in only 3, and
  higher by more than two in 1.
- **Split `cqr`** is lower in 10, by more than two standard errors in 1, and higher by
  more than two in 7, all from 10,000 pairs on.

**Where the gain comes from (round 2).** Paired differences in the worst deficit over
the same 27 cells, with their mean over the cells:

| Comparison | Lower | Lower by > 2 se | Higher by > 2 se | Mean difference |
|---|---|---|---|---|
| `quantile_matched` − `"quantile"` | 27 | 23 | 0 | −0.010 |
| `quantile_bag` − `"quantile"` | 25 | 9 | 1 | −0.018 |
| `cqr_cv` − `quantile_matched` | 25 | 11 | 1 | −0.015 |
| `cqr_cv` − `quantile_bag` | 26 | 23 | 0 | −0.008 |

- Covering more on average is part of the gain: the shift that gives `"quantile"`
  `cqr_cv`'s mean coverage lowers its worst deficit by 0.010 on average, 0.39 of
  `cqr_cv`'s 0.025. The share varies by level: 0.22 at 0.68, 0.43 at 0.90 and 0.49 at
  0.95 (ratios of the mean differences), with a median over cells of 0.30.
- The rest is not conservatism: `cqr_cv` is lower than the matched control in 25 of 27
  cells, by 0.015 on average, resolved in 11.
- Averaging the five fits gives most of it without covering more: the averaged fits'
  mean coverage is within 0.001 of `"quantile"`'s on average (higher by more than two
  standard errors in 4 cells, lower in none), and their worst deficit is lower by 0.018
  on average, 0.70 of `cqr_cv`'s gain, though resolved in only 9 cells.
- `cqr_cv` is lower than the averaged fits in 26 cells, resolved in 23, by 0.008 on
  average. That difference is not only a shift: CV+'s cutoff is an order statistic of
  q̂₋ₖ(θ) + sᵢ at each θ, not the fits' mean plus a constant, so it changes the shape
  too. The averaged fits shifted to `cqr_cv`'s mean coverage would separate the two,
  and were not run.
- The two decompositions do not agree (the averaging alone gives more than the shape
  left after matching the mean coverage, 0.018 against 0.015), so the effects are not
  additive; the shares above are approximate.

**Mean coverage below the band** 3√(α(1 − α)/n), fit-levels out of 135, without
"heteroscedastic_2d": `"quantile"` 1, `quantile_half` 14, `cqr` 3, and `cqr_swap`,
`cqr_cv` and `cqr_full` 0.

**Cost.** Mean CPU seconds per fit at 10,000 pairs: `cqr_swap` 0.69, `cqr_cv` 2.12 and
`cqr_full` 2.46 in round 1; `"quantile"` 0.41 and `cqr` 0.34 in the split experiment's
run on the same machine. The cost is in the learner fits: five on 80% of the pairs for
`cqr_cv`, six for `cqr_full`. `quantile_bag` makes the same five fits as `cqr_cv` but
recorded 3.16 s, about 1.5 times `cqr_cv`'s at every size; round 2 ran while the
machine was loaded by other work, but the times are process times and the cause is not
established, so its time is not compared.

## What this says

- **Settled:** cross-fitting answers the split experiment's objection. Using every pair
  for the shape, CV+ has lower worst deficits than `"quantile"` in 26 of 27 cells on the
  continuous examples, resolved in 15. None of its fit-levels has mean coverage below
  the band.
- **Settled by round 2:** the gain is not only conservatism. Matched to CV+'s mean
  coverage, `"quantile"` gains about two fifths as much (from a fifth at 0.68 to a half
  at 0.95); averaging CV+'s five fits, without covering more, gains about seven tenths
  as much. Either alone does less than CV+, which beats the matched control in 25 of 27
  cells and the averaged fits in 26.
- **Swapped halves:** `cqr_swap` is resolved lower than `"quantile"` in 14 cells against
  CV+'s 15, at a third of its learner cost, but at 10,000 pairs it is behind CV+ by 0.011
  on average and none of its three differences at 0.90 is resolved.
- **Not measured:** the sets' sizes. The matched control compares methods at equal mean
  coverage, which bounds what conservatism can explain, but does not measure power.
- **For the PR that adds CQR (DECISIONS #66):** the form to add is CV+ on the one-sided
  score, with CV+'s guarantee (Appendix A of the paper). Averaged fits for `"quantile"`
  itself, at five fits' cost, lower its worst deficit in 25 of 27 cells but are resolved
  lower in only 9 and higher in 1, with no finite-sample guarantee; whether to offer
  them is Josh's call (Q-25).
