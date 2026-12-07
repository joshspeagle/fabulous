# Conformalized quantile regression for the critical values (issue #107)

#107 proposes adding conformalized quantile regression (CQR) and its Mondrian form as
methods, and comparing them with `"quantile"`, `"pvalue"` and `"partition"` before
they enter the public API. This experiment makes that comparison for the critical
values ĉ_α(θ). The `"pvalue"` method is left out: its results on the same examples are
in `../2026-12-06-smooth-pvalue/`.

## The method

CQR is from Romano, Patterson and Candès, "Conformalized Quantile Regression",
arXiv:1905.03222 (2019), Section 4. They fit quantile regressions on one half of the
data and compute conformity scores on the other half. They then shift the fitted
quantiles by the (1 − α)(1 + 1/|I₂|)-th empirical quantile of those scores. Their
Theorem 1: under exchangeability the interval covers with probability at least 1 − α,
marginally, and at most 1 − α + 1/(|I₂| + 1) when the scores are almost surely
distinct.

Here the sets are {θ : λ(x; θ) ≤ ĉ_α(θ)}, so only an upper quantile is needed, and the
score is one-sided: sᵢ = tᵢ − q̂_α(θᵢ). The variants, all in `run.py`:

- **`cqr`.** q̂_α is the package's `"quantile"` fitted on half A of the pairs. The shift
  is the k-th smallest score on half B, k = ⌈(|B| + 1)(1 − α)⌉, the same index as the
  paper's. Its guarantee is marginal over the proposal, as for `"conformal"`.
- **`mondrian_cqr`.** The shift is computed per cell, by the package's `"partition"`
  fitted to (θ, s) on half B, one fit per level (`levels=[level]`). That method grows a
  tree on half of B and takes each cell's conformal quantile on the other half. Its
  minimum cell size, max(100, ⌈20/α⌉), is then 100, 201 and 400 pairs at 0.68, 0.90
  and 0.95. The `"partition"` baseline, fitted without levels, uses 400 at every level.
- **`quantile_half`.** q̂_α from half A alone, the uncorrected fit that CQR starts from.
- **`quantile`, `partition`, `conformal`.** The package's methods, fitted on all n pairs.

**Fixed before the run, not tuned:**
- the default learners, and halves of equal size;
- the four exact examples;
- n = 2,000, 10,000 and 50,000, with seeds 0 to 4;
- θ and x drawn from `np.random.default_rng([seed, n])`, as in `tests/exact_coverage.py`.

The split (`rng.permutation` in `run.py`) and the learners (through `fit_statistics`)
draw from that generator after the simulation. So the package's own methods here do not reproduce the
`tests/exact_coverage.py` RECORDED values exactly: those come from `fit`, which spawns
its generators.

**What is measured.** For each fit, from the exact law of the statistic:
- the worst deficit, max over θ of (level − C(θ));
- the proposal-weighted mean coverage minus the level, at 0.68, 0.90 and 0.95.

`analyze.out` holds every table, with seed standard deviations.

**Setup.** 360 fits, four at a time on 4 CPUs, one thread each (`OMP_NUM_THREADS=1`).
Python 3.13.18, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, at commit 6a4d529
plus this directory. The scripts run at that commit: `"conformal"` was later renamed `"marginal_conformal"` (#144).

**Limit on "counting".** `fit_statistics` is given no statistic, so it does not know
the statistic is discrete and does not project the cutoffs onto its values. Its
"counting" rows therefore do not compare with the package's results on that example.

## Results

**Mean coverage.** The band below is the one of #30's falsification test, 3√(α(1 − α)/n).
It is three binomial standard deviations of the coverage of one fixed region checked on
n pairs. It is used here as a common yardstick, not as a test of each method's
guarantee. For `cqr` and `quantile_half`, which calibrate on n/2 pairs, it is about 2.1
of their own standard deviations, which makes it stricter for them. The fit-levels
whose mean coverage falls below nominal by more than that band, out of 180 per variant:

| quantile | partition | conformal | quantile_half | cqr | mondrian_cqr |
|---|---|---|---|---|---|
| 5 | 9 | 20 | 27 | 3 | 6 |

All 20 for `"conformal"` are on "heteroscedastic_2d". There, at 0.68, its mean coverage
reads −0.016, −0.013 and −0.012 at the three sizes, with seed standard deviations of
0.012, 0.004 and 0.003. `"conformal"` is exactly valid marginally, so this is an error
of the measurement: the 30 × 30 grid, with the edges in it, is used as an equal-weight
quadrature of the uniform proposal. `quadrature.py` checks this
(`quadrature.out`). It refits `"conformal"` at 50,000 pairs for seeds 0 to 4 and
compares two ways of averaging its coverage at 0.68. The grid's equal weights give
−0.010 to −0.017; the mean over 200,000 θ drawn from the proposal gives −0.004 to
+0.003.

Every variant's mean coverage on that example carries this error. As an inference, the
error is largest for a method whose coverage varies most across θ, as `"conformal"`'s
does. So that example's counts are not comparable across variants, and the comparison
below leaves it out.

The other three examples show the correction at work. There, the uncorrected
`quantile_half` falls below the band in 14 fit-levels of 135 and `cqr` in 3. At 2,000 pairs on the Gaussian at 0.90,
the mean coverage is −0.015 (seed sd 0.011) for `quantile_half` and +0.008 (0.011) for
`cqr`.

**Worst deficit at 0.90**, mean over five seeds (seed sd):

| Example | n | quantile | quantile_half | cqr | mondrian_cqr | partition | conformal |
|---|---|---|---|---|---|---|---|
| gaussian | 2,000 | 0.117 (0.035) | 0.135 (0.050) | 0.088 (0.039) | 0.081 (0.025) | 0.108 (0.021) | 0.104 (0.009) |
| gaussian | 10,000 | 0.072 (0.014) | 0.090 (0.015) | 0.081 (0.022) | 0.067 (0.019) | 0.050 (0.006) | 0.104 (0.006) |
| gaussian | 50,000 | 0.039 (0.007) | 0.042 (0.003) | 0.043 (0.003) | 0.064 (0.026) | 0.035 (0.002) | 0.104 (0.001) |
| heteroscedastic | 2,000 | 0.127 (0.023) | 0.143 (0.029) | 0.124 (0.035) | 0.124 (0.032) | 0.191 (0.035) | 0.180 (0.025) |
| heteroscedastic | 10,000 | 0.074 (0.018) | 0.093 (0.020) | 0.100 (0.020) | 0.116 (0.031) | 0.108 (0.030) | 0.183 (0.006) |
| heteroscedastic | 50,000 | 0.039 (0.014) | 0.060 (0.013) | 0.061 (0.014) | 0.067 (0.014) | 0.041 (0.004) | 0.179 (0.003) |
| heteroscedastic_2d | 2,000 | 0.226 (0.037) | 0.221 (0.044) | 0.199 (0.038) | 0.189 (0.049) | 0.277 (0.025) | 0.242 (0.014) |
| heteroscedastic_2d | 10,000 | 0.111 (0.017) | 0.170 (0.029) | 0.159 (0.034) | 0.151 (0.027) | 0.184 (0.015) | 0.246 (0.003) |
| heteroscedastic_2d | 50,000 | 0.072 (0.021) | 0.079 (0.015) | 0.074 (0.012) | 0.103 (0.023) | 0.111 (0.013) | 0.245 (0.002) |

Two variants fitted with the same seed share that seed's simulated pairs, so their
difference is paired. Below are the paired differences cqr − quantile in the worst
deficit at 0.90 on the continuous examples (Gaussian, heteroscedastic,
heteroscedastic_2d), each with its standard error d.std(ddof=1)/√5 over the five seeds:

- At 2,000 pairs: −0.029 (0.026), −0.003 (0.011) and −0.027 (0.016). CQR is lower on
  all three, but none of the three is resolved.
- At 10,000 pairs: +0.009 (0.010), +0.025 (0.016) and +0.048 (0.020).
- At 50,000 pairs: +0.004 (0.002), +0.023 (0.008) and +0.003 (0.011).

From 10,000 pairs on, CQR is never lower than `"quantile"` on all pairs. It is higher
by more than two standard errors in 2 of the 6 cells: "heteroscedastic_2d" at 10,000
and "heteroscedastic" at 50,000.

As an inference, CQR's local deficits follow those of the half-data fit it corrects:
`quantile_half` and `cqr` differ by less than the larger of their two seed standard
deviations in every row. A constant shift moves every θ alike and cannot repair the
shape.

The Mondrian form, a shift per learned cell, does not consistently lower the worst
deficit relative to `cqr`. The paired differences mondrian_cqr − cqr at 10,000 pairs
are −0.014 (0.011), +0.016 (0.012) and −0.008 (0.009), none resolved. At 50,000 pairs
they are +0.021 (0.010), +0.006 (0.010) and +0.028 (0.012): higher on all three, by
more than two standard errors on the Gaussian and "heteroscedastic_2d". All its cells
together take their shifts from the n/4 pairs of B's conformal half.

A fit at 10,000 pairs took 0.34 s for `cqr` and 0.41 s for `"quantile"`: the mean CPU
time of 20 fits each (four examples, five seeds), in the same run.

## What this settles

- **Settled:** CQR adds what it promises, mean coverage at the nominal level in finite
  samples. On the three examples where the measure is sound, the uncorrected half fit
  misses the band in 14 of 135 fit-levels and CQR in 3.
- **Settled:** CQR does not lower the local deficits that the package's sets are judged
  by. From 10,000 pairs on, it is never lower than `"quantile"` on all pairs, and it is
  higher by more than two paired standard errors in 2 of 6 cells. As an inference, its
  local shape comes from half the data. The Mondrian form does not lower it either.
- **Not tried:** cross-fitted CQR, with the halves swapped and the two shifted fits
  averaged, which would use all pairs for the shape. Its marginal guarantee would then
  need its own argument.
- **For Josh (Q-23):** whether CQR enters the API. The recommended default is not yet,
  and work continues on that default.
