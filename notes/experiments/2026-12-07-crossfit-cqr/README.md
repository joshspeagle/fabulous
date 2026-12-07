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
  exchangeability and a symmetric fitting algorithm; that the bound carries over to the
  upper end alone is an inference from their argument, not a result they state.
- **`cqr_full`.** q̂_α fitted on all n pairs and shifted by the ⌈(1 − α)(n + 1)⌉-th
  smallest of the same out-of-fold scores. It has no finite-sample guarantee: its scores
  are not those of the fit it shifts.

They are compared with `"quantile"` on all n pairs, `quantile_half` (the uncorrected
fit on half A) and split `cqr`, whose records are in `../2026-12-06-cqr/run.jsonl`.

**Fixed before the run, not tuned:** K = 5, the default learner of `"quantile"`, and
everything the split experiment fixed: the four exact examples, n = 2,000, 10,000 and
50,000, seeds 0 to 4, and θ and x drawn from `np.random.default_rng([seed, n])`. Each
seed's pairs are the same across all variants of both experiments, so differences
between variants are paired by seed. The folds and the learners draw from the generator
after the simulation, so the six variants do not share their splits.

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
  The exception is the Gaussian at 50,000 pairs and 0.68, higher by 0.008 (0.004).
- **`cqr_swap`** is lower in 25, by more than two standard errors in 14, and higher by
  more than two in none.
- **`cqr_full`** is lower in 22 but by more than two standard errors in only 3, and
  higher by more than two in 1.
- **Split `cqr`** is lower in 10, by more than two standard errors in 1, and higher by
  more than two in 7, all from 10,000 pairs on.

**Is the gain only conservatism?** A method that covers more on average also has
smaller deficits. The cross-fitted variants do cover a little more on average than
`"quantile"`, which under-covers slightly. At 0.90 and 10,000 pairs, the mean coverage
minus the level is −0.0028, −0.0018 and −0.0041 for `"quantile"` on the three continuous
examples, against +0.0008, +0.0043 and +0.0040 for `cqr_cv`: differences of 0.004 to
0.008. The worst deficit falls by 0.023, 0.013 and 0.021. At 50,000 pairs the
differences in mean coverage are 0.0009 to 0.0038 and the worst deficit falls by 0.007
to 0.021. So most of the gain is in the shape, not the average. This compares averages
with worst cases; a check of the sets' sizes would settle it and is not made here.

**Mean coverage below the band** 3√(α(1 − α)/n), fit-levels out of 135, without
"heteroscedastic_2d": `"quantile"` 1, `quantile_half` 14, `cqr` 3, and `cqr_swap`,
`cqr_cv` and `cqr_full` 0.

**Cost.** Mean CPU seconds per fit at 10,000 pairs: `cqr_swap` 0.69, `cqr_cv` 2.12 and
`cqr_full` 2.46 in this run; `"quantile"` 0.41 and `cqr` 0.34 in the split experiment's
run on the same machine. CV+ fits five learners on 80% of the pairs each and takes an
order statistic over all n pairs at each θ, O(n) per θ against O(1) for the others.

## What this says

- **Settled:** cross-fitting answers the split experiment's objection. Using every pair
  for the shape, CV+ has lower worst deficits than `"quantile"` almost everywhere on the
  continuous examples, resolved in 15 of 27 cells, with mean coverage at or
  above the level. The averaged halves come close at a third of the cost.
- **As an inference:** the gain is the averaging of several fits, as in Q-22
  (`../2026-12-07-net-regularization/`). `cqr_full` uses all the pairs for one fit and
  gains least; `cqr_swap` and `cqr_cv` average two and five fits.
- **Not tried:** `"quantile"` itself with averaged learners and no conformal shift, which
  would separate the averaging from the shift; and the sets' sizes.
- **For the PR that adds CQR (DECISIONS #66):** `cqr_cv` is the form to add, with its
  guarantee stated as CV+'s, or `cqr_swap` where its cost matters. The comparison above
  should be repeated against the averaged `"quantile"` before CQR is recommended over it.
