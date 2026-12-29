# Normal scores as the target of `"quantile"` (#202)

`"quantile"` and `"quantile_conformal"` fit their learners to (t − m)/s, with m the median
of the calibration statistics and s their interquartile range, one scale for every θ. Where
the statistic's own scale varies with θ, an error that is small on the scale s can exceed
the critical value itself. The hard case `scale` of `tests/exact_coverage.py`, whose
statistic varies by a factor 10⁶ in scale, isolates this failure. Do the normal scores of
the statistic, as the target, remove the failure without a loss of coverage elsewhere?

## The two targets

- **`present`**: (t − m)/s, and cutoffs mapped back by c = m + s·f(θ) (DECISIONS #51).
- **`normal_scores`**: g(t) = Φ⁻¹(F̂(t)), with F̂ the empirical distribution of the statistics
  that the learner is fitted to, and cutoffs mapped back by c = g⁻¹(f(θ)). Quantiles are
  equivariant under any increasing map, so the level that the learner fits does not change.
  - Tied statistics share their middle rank, F̂(a) = (#{tᵢ < a} + ½ #{tᵢ = a})/n, and g is
    linear between the distinct values. A constant statistic has the one score 0.
  - Above the largest statistic, g and g⁻¹ continue along the line from the median, whose
    score is 0, to the largest. Below the smallest, g is constant and g⁻¹ gives the
    smallest, so no cutoff falls below every calibration statistic.
  - An infinite statistic has the largest finite score plus 1, as on the present scale.
  - g⁻¹ is taken at z + 4ε(1 + |z|), with ε the spacing of float64 at 1, so that a cutoff
    fitted at an atom up to the learner's rounding accepts the atom.

The intercept of the default network is shifted to the pinball minimizer on the scale of its
targets (DECISIONS #74), for both targets. Whether t ≤ c is the same as whether g(t) ≤ f(θ)
for the statistics fitted, so after the shift the fraction 1 − α of them lies at or below
the cutoffs on either scale.

**`"quantile_conformal"`.** The scores of CV+ are residuals on the learners' scale,
sᵢ = g₋ₖ(tᵢ) − f₋ₖ(θᵢ) for pair i of fold k, where both the map g₋ₖ and the fit f₋ₖ use the
pairs outside fold k. The cutoff ĉ_α(θ) is the ⌈(1 − α)(n + 1)⌉-th smallest of
g₋ₖ₍ᵢ₎⁻¹(f₋ₖ₍ᵢ₎(θ) + sᵢ) over the n scored pairs. The guarantee, a marginal coverage of at
least 1 − 2α − √(2/n), is that of Barber, Candès, Ramdas and Tibshirani, "Predictive
inference with the jackknife+", arXiv:1905.02928, Theorem 4. Its proof compares the scores
of two pairs under the fit that leaves both of their folds out. It uses that the pairs are
exchangeable and that the fit is symmetric in its training pairs, and nothing of the form of
the score. Ranks are symmetric, so (g₋ₖ, f₋ₖ) is such a fit. A statistic t > ĉ_α(θ) has
g₋ₖ₍ᵢ₎(t) − f₋ₖ₍ᵢ₎(θ) > sᵢ for at least ⌈(1 − α)(n + 1)⌉ of the pairs, and this is the event
whose probability the theorem bounds. The step needs g₋ₖ to be strictly increasing from its
smallest value upward, which holds here. Below that value g₋ₖ is constant. Where
f₋ₖ₍ᵢ₎(θ) + sᵢ lies below every score of g₋ₖ₍ᵢ₎, the inequality holds for every t, so the code
counts the pair as below every cutoff. Its cutoff can then be less than the order statistic
above, and the bound still holds. The present target keeps its residuals on the scale of t.

## Design

- **Evaluation.** The exact coverage at each θ of a grid, from the law of the statistic
  (`tests/exact_coverage.py`), so the randomness is that of the calibration pairs and the
  learner. For each fit and level, `run.py` records the worst coverage over θ and where it
  is, the mean coverage and the mean absolute local error under the proposal, the share of
  the proposal that a set holds (the mean over 500 fresh observations), and the CPU time of
  the fit.
- **Pairing.** The two targets share the pairs, the folds and the learners' seeds.
- **The default network**: the four examples and the five hard cases, both methods, 2,000,
  10,000 and 50,000 pairs, the levels 0.68, 0.90 and 0.95, ten seeds.
- **Two other learners**, with 10,000 pairs: linear quantile regression
  (`QuantileRegressor(alpha=0)`) and `boosting_quantile()`, on `gaussian`,
  `heteroscedastic`, `counting`, `scale` and `proportional`. The last is defined in `run.py`:
  λ = x² with x ~ N(0, 1 + θ) and θ uniform on [0, 9], so that ĉ_α(θ) is linear in θ. The
  linear learner is correct there on the present scale and misspecified on normal scores.
- **The reduced design** (`--design reduced`) leaves out `"quantile_conformal"` with 50,000
  pairs, and `"quantile_conformal"` with the two other learners. This is the design that ran.

## Criteria

The issue fixed these before any fit. The readings in *italics* were fixed with this file.
A first look at three seeds of four cases (below) came before the run.

1. On `scale`, the mean worst coverage of 90% sets is at least 0.85. *With 10,000 pairs, the
   size at which the failure was measured, for each method; the other sizes are reported.*
2. On the other cases, ten seeds are compared in pairs, and no loss is significant at 5%
   after Holm's correction. *The quantity is the worst coverage, the test is the one-sided
   paired t test, and the network's comparisons at one level are one family (8 cases × the
   methods and sizes). Each of the three levels must pass.* One family of all levels would
   be three times as large and would detect less.
3. The average over cases does not fall. *The mean difference in the worst coverage of 90%
   sets over the 8 other cases and the sizes, for each method, is at least 0.* If the target
   had no effect at all, this would fail half of the time, so its standard error is reported
   beside it.

*The two other learners are reported with the same tests and do not decide: the target is
the calibrator's, not the learner's, so a loss there is a cost to be weighed.*

If a criterion fails, the issue asks for one alternative, a scale fitted as a function of θ.
One form was tried in the first look and is the one that ran (`alternative.py`). It fits the
conditional median m̂(θ) and the median ŝ(θ) of |t − m̂(θ)| on normal scores, and then the
quantile of (t − m̂(θ))/ŝ(θ). It costs two more fits for each set of levels, needs a floor for
ŝ where an atom holds half of the probability, and is not in the package.

**Power.** With ten seeds and 48 comparisons in a family, a loss of 1.7 standard deviations of
the paired difference is found with probability 0.81 when its p-value is the smallest. With
the 40 of the reduced design, 1.6 standard deviations are found with probability 0.77. In the first look that standard deviation was
0.005 to 0.016 at 0.90, so the design finds losses of about 0.01 to 0.03.

## First look

`"quantile"` with the network, 10,000 pairs, level 0.90, seeds 0 to 2. The run
repeats these fits. The worst coverage:

| Case | present | normal scores | mean |
|---|---|---|---|
| `scale` | 0.762, 0.781, 0.000 | 0.879, 0.881, 0.858 | 0.514 → 0.873 |
| `step` | 0.795, 0.819, 0.766 | 0.770, 0.800, 0.751 | 0.794 → 0.773 |
| `heteroscedastic` | 0.861, 0.885, 0.880 | 0.889, 0.885, 0.880 | 0.876 → 0.885 |
| `nuisance` | 0.876, 0.870, 0.870 | 0.893, 0.893, 0.870 | 0.872 → 0.885 |

On `step`, normal scores are lower in each seed, next to the jump at θ = 0, where both targets
miss the bound of `tests/test_calibration_coverage.py`. If the difference holds over ten
seeds, criterion 2 fails there.

On the same pairs, the alternative above gave 0.871, 0.759, 0.877 and 0.878.

## Results

`analyze.out` holds every comparison and `step.out` the coverage near the jump of `step`.
1,100 fits of the reduced design, 50 of the alternative and 20 for `step.out`, at commit
c93ccef plus the maps of this change, two at a time on a 4-core 2.3 GHz Xeon with one thread
each. Python 3.13.18, NumPy 2.6.0, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.16.0.

The code that ran lacks two margins against rounding, that of g⁻¹ above and a smallest
positive number in the bisection of `"quantile_conformal"`. On 23 fits with seed 0 they change
the coverage by at most 2·10⁻¹⁴ at any θ: `"quantile"` on the nine cases and
`"quantile_conformal"` on four, with 2,000 pairs, and the ten fits of the other two learners.

**Criterion 1 passes.** The mean worst coverage of 90% sets on `scale`:

| Method | n | present | normal scores |
|---|---|---|---|
| `"quantile"` | 2,000 | 0.062 | 0.828 |
| `"quantile"` | 10,000 | 0.279 | 0.869 |
| `"quantile"` | 50,000 | 0.599 | 0.882 |
| `"quantile_conformal"` | 2,000 | 0.630 | 0.826 |
| `"quantile_conformal"` | 10,000 | 0.832 | 0.869 |

**Criterion 2 fails, on `step` alone.** The significant losses are 12 of the 120
comparisons, all on `step`: every method and size at 0.68 and 0.90, and two of five at 0.95.
The difference in the worst coverage on `step`, with its standard error:

| Method | n | 0.68 | 0.90 | 0.95 |
|---|---|---|---|---|
| `"quantile"` | 2,000 | −0.0144 (0.0018) | −0.0145 (0.0035) | −0.0060 (0.0031), not significant |
| `"quantile"` | 10,000 | −0.0124 (0.0014) | −0.0144 (0.0017) | −0.0069 (0.0021), not significant |
| `"quantile"` | 50,000 | −0.0141 (0.0015) | −0.0139 (0.0015) | −0.0085 (0.0020) |
| `"quantile_conformal"` | 2,000 | −0.0123 (0.0019) | −0.0110 (0.0025) | −0.0056 (0.0028), not significant |
| `"quantile_conformal"` | 10,000 | −0.0154 (0.0009) | −0.0155 (0.0016) | −0.0052 (0.0012) |

**Criterion 3 passes, mostly through `edge`.** The average difference in the worst coverage
over the 8 other cases and the sizes, and without `edge`:

| Level | `"quantile"` | without `edge` | `"quantile_conformal"` | without `edge` |
|---|---|---|---|---|
| 0.68 | +0.0144 (0.0026) | +0.0037 (0.0012) | +0.0123 (0.0014) | +0.0021 (0.0013) |
| 0.90 | +0.0176 (0.0022) | +0.0016 (0.0008) | +0.0196 (0.0021) | +0.0027 (0.0010) |
| 0.95 | +0.0184 (0.0015) | +0.0026 (0.0004) | +0.0202 (0.0023) | +0.0029 (0.0005) |

**Without the seeds of the first look.** Seeds 3 to 9 alone give each criterion the same
verdict. Their differences at 0.90 with 10,000 pairs and `"quantile"` are −0.012 on `step`,
−0.000 on `heteroscedastic` and +0.012 on `nuisance`, against −0.020, +0.009 and +0.013 for
seeds 0 to 2.

**The two other learners.** With linear quantile regression, the worst coverage of 90% sets
on `scale` rises from 0.000 to 0.659. On `proportional`, where that learner is correct on the
present scale, it falls from 0.891 to 0.878 (Holm's p 0.002), and the mean absolute local
error rises by 0.013. The loss there at 0.95, 0.009, is significant too. With
`boosting_quantile()` one of 15 comparisons is significant, a loss of 0.007 on
`heteroscedastic` at 0.95 (Holm's p 0.017). The mean time of a fit differs by at most 8%
between the targets.

**The alternative fails too.** `"quantile"` with 10,000 pairs, ten seeds. The level is 0.90,
and the p-value is Holm's over the four cases other than `scale`, for a loss against the
present target:

| Case | present | normal scores | p | fitted scale | p |
|---|---|---|---|---|---|
| `scale` | 0.279 | 0.869 | | 0.863 | |
| `step` | 0.812 | 0.797 | <0.001 | 0.781 | 0.003 |
| `edge` | 0.678 | 0.817 | 1 | 0.831 | 1 |
| `heteroscedastic` | 0.882 | 0.885 | 1 | 0.882 | 1 |
| `nuisance` | 0.874 | 0.886 | 1 | 0.872 | 1 |

On `step` its loss is significant at 0.68 and 0.95 as well, 0.020 and 0.033, and larger than
that of normal scores at each level. A fit takes 17.5 s of CPU time against 9.0 s.

**The loss on `step`.** With 10,000 pairs and `"quantile"`, both targets miss the level most
at the grid's first point past the jump, θ = 0.005. The mean coverage there at 0.90 is 0.812
with the present target and 0.797 with normal scores, and the difference is 0.010 at
θ = 0.015 and at most 0.005 from θ = 0.025 on. The coverage is below the level by more than
the bound of the hard cases over a mean width of 0.020 and 0.025 in θ at 0.90, 0.023 and
0.027 at 0.68, and 0.026 for both at 0.95, of a range of 2. Below the jump both cover too
much, up to 0.987 and 0.984 at 0.90. The mean absolute local error under the proposal differs
by at most 0.0006. A fit that passes through a jump continuously has a cutoff between those
of the two sides, and the map sets which one. Halfway on the learner's scale, the exact law
gives a coverage above the jump of 0.807 on the present scale and 0.767 on normal scores at
0.90, and 0.568 and 0.527 at 0.68, because the statistic halfway in score is below the
halfway statistic. This agrees with the sign of the loss.

**Outcome.** Criterion 2 fails for normal scores and for the alternative, so by the rule of
the issue the target stays as it is. The evidence is recorded for a decision on the default
(`notes/decisions/202.md`). On 2026-12-29 the maintainer decided for normal scores with this
evidence. The present target of this page is no longer in the package, so the scripts run on the
commit f47e75f and earlier.
