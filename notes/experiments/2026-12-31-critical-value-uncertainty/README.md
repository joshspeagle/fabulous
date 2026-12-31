# How well a critical value is known (#109)

`Calibrator` learns ĉ(θ) from a finite calibration set and reports no error for it. Can it report
a standard error se(θ) at each θ, and how much volume do the conservative sets
λ ≤ ĉ(θ) + z·se(θ) add?

## Protocol

Written on 2026-12-31, before any result. Only the time of a fit and the agreement of
`batched.py` with the package's network (`check.py`, seed 900) were known.

**The learner.** Method `"quantile"` with its default network on normal scores, at levels 0.68,
0.90 and 0.95. `batched.py` trains many such networks at once.

**Estimate A, refits.** 16 refits on n pairs drawn with replacement, each with its own map to
normal scores and its own seed. se is their standard deviation at each θ, in the units of the
statistic. The 95% band is ĉ ± t·se, with t = 2.13 the Student quantile for 15 degrees of
freedom, since 1.96 holds 93% with 16 refits. The band with 1.96 is reported too. Four further
refits keep the pairs and change the seed alone, which gives the learner's own variation.

**Estimate B, binomial.** On the scale of the scores, se = √(α(1 − α)/m) / f̂. The map back to
the statistic is applied at the fit ± se. The band is ĉ ± 1.96·se.

- 1/f̂ is the difference quotient of the quantiles of the residuals of the nearest max(200, n/10)
  pairs, at q ± h. h is the bandwidth of Hall and Sheather, at most α/2.
- m, the effective number of neighbors, is chosen in three ways:
  - **placebo** (the main one): the learner is fitted once more on the same θ, to standard normal
    draws that do not depend on θ. Their quantile z_q and density φ(z_q) are known, so the mean
    square v of the fit's error gives m = α(1 − α)/(φ(z_q)² v). One m for the three levels, from
    the mean of 1/m. It costs one more fit.
  - **leverage**: m(θ) = 1/(φ(θ)ᵀ(ΦᵀΦ)⁺φ(θ)), with φ(θ) the last hidden layer and an
    intercept, and Φ its values at the pairs. No further fit.
  - **window**: the k of 25, 50, 100, ... up to n/2 whose nearest-neighbor quantile has the
    smallest leave-one-out pinball loss, over at most 2,000 pairs. No further fit.

**Cases.** Smooth: `gaussian`, `heteroscedastic`, `heteroscedastic_2d`. Hard, reported apart:
`scale` and `step` of `tests/exact_coverage.py`. 2,000 and 10,000 pairs. The grids of θ and their
weights under the proposal are those of `tests/exact_coverage.py`.

**Calibration sets.** Seeds 0 to 7 on the smooth cases and 0 to 4 on the hard ones have both
estimates. Seeds up to 23 have the plain fit alone. The 24 plain fits give the mean error
b(θ) and the spread sd(θ) of ĉ(θ) between calibration sets.

**Criterion**, for each estimate. The share of θ, weighted by the proposal, whose band holds the
exact c(θ) is averaged over the sets.
1. In each of the 18 cells (3 smooth cases, 2 sizes, 3 levels) it is within three standard errors
   between sets of 0.95. The issue's goal is an honest band, so a band that holds too often fails
   too. With 8 sets, three standard errors are exceeded by chance in 2% of cells, so 0.4 of 18
   cells are expected to fail for an exact band.
2. At each size, the mean over the 9 cells is within three standard errors of 0.95. A set is the
   unit, since its three levels err together. This finds smaller misses than one cell can.

An estimate passes with both.

**Also reported.** se against sd(θ). The share of the squared error that is b². The share of θ held
after b(θ) is subtracted. The correlation over θ of se with |ĉ − c|, also relative to c, and that of
sd(θ), which no estimate is expected to exceed by much. The worst coverage and the volume of the
sets with z = 0, 1 and 1.645: the volume is the share of the proposal that a set holds, over
2,000 fresh observations. Fewer refits (4 and 8). The misfit check of `fit` on the cutoffs ĉ and
on ĉ + 1.645·se.

**Seeds.** Pairs and the plain fit use `tests/exact_coverage.py`'s seed (s, n), so the plain fit is
the package's. Refits, placebo draws and the misfit check use (109, n, s). The fresh observations
use 109.

**Stopping rule.** All sets are run once. If the CPU time reaches 10,000 s, the run stops at the
last complete seed, with at least 5 seeds in each cell. No seed is replaced or added.

**What was cut to fit the time.** `edge`, `infinite`, `nuisance` and `counting`, 50,000 pairs, more
than 16 refits, and sets 5 to 7 on the hard cases.

## Review, 2026-12-31

A review found an error in the analysis of criterion 2. The smooth cases share their seeds and were
treated as independent. Averaged for each seed first, `window` fails criterion 2 as well.

## Results

Commit d5a0a1d, 240 jobs, 6,400 s of CPU. No set was replaced. After 33 full sets the networks
trained in groups of 6 in place of 24, a change by rounding. `after.py` was written later. In
parentheses are standard errors between sets.

**No estimate passes the criterion.** The mean share of θ held on the smooth cases:

| Estimate | Cells of 18 that fail | 2,000 pairs | 10,000 pairs | Verdict |
|---|---|---|---|---|
| refits, 2.13·se | 1 (too low) | 0.922 (0.006), z = −4.5 | 0.910 (0.007), z = −6.1 | fails 1 and 2 |
| refits, 1.96·se | 5 (too low) | 0.901 (0.007), z = −7.3 | 0.885 (0.008), z = −8.2 | fails 1 and 2 |
| placebo | 11 (too low) | 0.836 (0.019), z = −5.9 | 0.792 (0.029), z = −5.5 | fails 1 and 2 |
| leverage | 6 (too high) | 0.971 (0.003), z = +6.2 | 0.956 (0.004), z = +1.5 | fails 1 and 2 |
| window | 8 (too high) | 0.960 (0.004), z = +2.3 | 0.967 (0.004), z = +4.0 | fails 1 and 2 |

**The refits measure the spread, and the bands miss by the bias.** Their se is 0.90 to 1.13 times
sd(θ), in root mean square. With the mean error of the other 23 sets subtracted, the band holds c at
0.945 (0.008) and 0.941 (0.012) of θ. The bias is a share of 0.00 to 0.04 of the squared error on
`gaussian`, 0.12 to 0.69 on the heteroscedastic cases, and 0.66 to 0.87 on `step`. The refits repeat
it, so they cannot show it. The seed alone gives 0.20 to 0.60 of sd(θ).

**A kink and a jump differ.** At the kink θ = 0 of the heteroscedastic cases ĉ is 0.16 to 0.74 of c
too high, and the sets cover too much. At the jump of `step` ĉ is 0.90 to 1.27 of c too high on one
side and 0.38 to 0.49 too low on the other, where the sets at level 0.90 cover 0.79. The lowest
coverage on the smooth cases is away from the kink, where ĉ is at most 0.12 of c too low.

**The binomial estimates have the wrong size.** The placebo se is right on `gaussian` (0.93 to 1.13
of sd), whose law hardly changes with θ, and 0.57 to 0.86 of sd on the others. The leverage and
window se are 1.2 to 2.8 times sd on the smooth cases. Their bands hold c because the excess width
covers the bias. The leverage se exceeds sd by factors of 4 to 167 in six cells at 2,000 pairs.

By case, with se from the refits. The share held is a mean over the levels. The other columns are at
level 0.90, and the volume is relative to the plain sets.

| Case | Pairs | Held | Worst coverage, plain | z = 1.645 | Volume, z = 1 | z = 1.645 |
|---|---|---|---|---|---|---|
| gaussian | 2,000 | 0.951 (0.020) | 0.880 (0.003) | 0.907 (0.004) | 1.031 (0.002) | 1.050 (0.004) |
| heteroscedastic | 2,000 | 0.913 (0.023) | 0.872 (0.004) | 0.892 (0.003) | 1.036 (0.001) | 1.058 (0.002) |
| heteroscedastic_2d | 2,000 | 0.903 (0.012) | 0.812 (0.020) | 0.866 (0.004) | 1.101 (0.003) | 1.166 (0.005) |
| gaussian | 10,000 | 0.926 (0.023) | 0.883 (0.002) | 0.895 (0.003) | 1.016 (0.001) | 1.026 (0.001) |
| heteroscedastic | 10,000 | 0.868 (0.026) | 0.883 (0.002) | 0.894 (0.001) | 1.021 (0.001) | 1.034 (0.001) |
| heteroscedastic_2d | 10,000 | 0.935 (0.008) | 0.864 (0.002) | 0.884 (0.002) | 1.055 (0.001) | 1.091 (0.002) |
| *scale* | 2,000 | 0.923 (0.018) | 0.830 (0.012) | 0.865 (0.010) | 1.010 (0.000) | 1.016 (0.000) |
| *step* | 2,000 | 0.850 (0.024) | 0.789 (0.006) | 0.822 (0.005) | 1.014 (0.001) | 1.023 (0.001) |
| *scale* | 10,000 | 0.957 (0.014) | 0.872 (0.004) | 0.891 (0.003) | 1.005 (0.000) | 1.009 (0.000) |
| *step* | 10,000 | 0.943 (0.007) | 0.787 (0.011) | 0.810 (0.010) | 1.006 (0.000) | 1.010 (0.001) |

**The conservative sets reduce under-coverage.** On the smooth cases ĉ + 1.645·se ≥ c at 0.919
(0.008) and 0.915 (0.010) of θ, for a nominal 0.95. The share of θ with a coverage more than 0.01
below the level is 0.01 to 0.44 for the plain sets and 0 to 0.08 for the conservative ones.

**One factor for all θ does as well.** (1 + δ)·ĉ at the volume of ĉ + 1.645·se leaves 0 to 0.06 of θ
that far below. Its δ was matched with se, so it is no method without se. The gain of se in worst
coverage is −0.003 to 0.015 on the smooth cases, and up to 0.012 on the hard ones at 0.68.

**Cost.** One fit of the package takes about 10 s of CPU at 2,000 pairs and 13 s at 10,000. 16
refits trained together take 30 to 37 s and 79 to 94 s, so eight cost about 1.7 and 3.4 fits.

**The misfit check.** It warns in 4 of the 10 fits on `step` and in 2 of the 48 on the smooth cases.
On ĉ + 1.645·se it never warns, though c exceeds it at a level at all 19 flagged misses over 0.03.

## Recommendation

I would not add conservative sets. They raise the worst coverage at 0.90 by 0.01 to 0.05 and leave
fewer θ below nominal. But they reach the level in one of ten cells there, and one factor for all θ
does as well at the same volume. The maintainer rules on the issue.

If a standard error is still wanted, take it from refits, and document it as the spread of ĉ between
calibration sets, without the bias. The interface would be `Calibrator(..., refits=8)` and
`critical_values(theta, level, return_std=True)`, which returns ĉ and se of the same shape.

**Not tested.** Infinite and discrete statistics, a nuisance maximum, `edge`, more than two
parameters, 50,000 pairs, other methods and learners. `raw/`, the arrays of `run.py`, is not kept.
