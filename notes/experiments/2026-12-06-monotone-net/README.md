# Where the monotone network's Ĝ goes wrong (issue #30)

Josh ruled that the smooth learners run on PyTorch (DECISIONS #59). The candidate is e1's
MonotoneNet (`../2026-12-06-pvalue-deficit/e1/smooth.py`). Its `"pvalue"` sets halved the
default's worst deficits on the continuous examples
(`../2026-12-06-smooth-pvalue/README.md`), but under-cover at 0.68 and over-cover at
0.95. This experiment measures where the network's estimate Ĝ(τ ∣ θ) departs from the
exact survival function G(τ ∣ θ) = P(Λ ≥ τ ∣ θ), finds the cause, and measures the
coverage of the network once the cause is removed.

## Setup

- **The network.** `net.py` holds e1's network unchanged, with a choice of its basis in z.
  - logit Ĝ = a(θ) − s(θ)z − Σₖ cₖ(θ)bₖ(z), with s, cₖ ≥ 0 and each bₖ increasing.
  - z is the Gaussianized pooled cutoff.
  - There are 16 knots with width 0.25.
  - The θ-network has two tanh layers of 64 units.
  - It trains with AdamW and early-stops on the last 10% of rows.
  - e1's basis is "convex", softplus((z − κₖ)/h). Under it the log-odds is concave in z.
- **The diagnosis** (`diagnose.py`).
  - It fits 10,000 pairs per seed, seeded as `tests/exact_coverage.py` seeds them, for seeds 0 to 4.
  - It compares Ĝ with G = 1 − u at τ = F⁻¹(u), the exact u-quantile of the statistic's law, for u = 0.025, 0.05, ..., 0.975, at every θ of the coverage grid.
  - It reports two summaries: the proposal-weighted mean of Ĝ − G over θ (the bias), and the same mean of |Ĝ − G| (the error).
  - It covers "gaussian" and "heteroscedastic".
  - Its records are in `diagnose.jsonl` and its printed output in `diagnose*.out`, one file per round.
- **The coverage** (`coverage.py`) uses the runner of `../2026-12-06-smooth-pvalue/run.py`.
  - It covers the four examples at 2,000, 10,000 and 50,000 pairs, seeds 0 to 4, 60 fits per learner.
  - Its records are in `coverage.jsonl`.
  - The setting was fixed before the run and not tuned.

Machine: 4 CPUs, `OMP_NUM_THREADS=1`, one PyTorch thread per fit. Python 3.13.18,
PyTorch 2.15.0+cpu, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, at commit e8d6cbc
plus this directory.

## What the diagnosis found

The rounds are listed in the order they were run. Each figure below is a mean over the
five seeds.

1. **On the real 0/1 labels, no change of the network removes the pattern.** e1's network
   puts Ĝ about 0.006 too high at G = 0.68 and about 0.011 to 0.014 too low at G = 0.32.
   The following changes leave that pattern in place:
   - another basis ("both", convex and concave terms; or "sigmoid");
   - no weight decay;
   - 200 epochs with patience 20;
   - 64 knots, wide or narrow.

   Mean |bias| over u stays between 0.006 and 0.012 (`diagnose.out`, `diagnose2.out`,
   `diagnose3.out`).
2. **The Gaussianized cutoff is needed.** Replacing it by (τ − median)/IQR raises the mean
   |bias| to 0.074 and 0.077 (`diagnose4.out`). The scikit-learn MLP of
   `../2026-12-06-smooth-pvalue` has a mean |bias| of 0.010 and 0.011, about as large as
   the network's, and a larger maximum (0.063 and 0.072).
3. **With noiseless labels, the convex basis is biased and a non-convex basis is not.**
   This is the decisive round (`diagnose5.out`, `diagnose6.out`). The same network is
   fitted to the exact G(τ ∣ θ) of each training row in place of its 0/1 label
   (`net.ExactLabels`), so any error left comes from the network and its fit, not from
   the labels' noise.

   | Basis, exact labels | Gaussian: mean abs. bias | Gaussian: max abs. bias | Heteroscedastic: mean abs. bias | Heteroscedastic: max abs. bias |
   |---|---|---|---|---|
   | convex (e1) | 0.0057 | 0.0135 | 0.0067 | 0.0107 |
   | convex, 200 epochs | 0.0044 | 0.0112 | 0.0031 | 0.0078 |
   | convex, 256 units | 0.0048 | 0.0115 | 0.0040 | 0.0091 |
   | both | 0.0007 | 0.0018 | 0.0018 | 0.0032 |
   | sigmoid | 0.0005 | 0.0017 | 0.0012 | 0.0028 |

   The convex basis's bias has the same sign in all five seeds at 32 and 36 of the 39
   values of u. At its largest, its mean is 25 and 31 standard errors of the seed mean;
   it exceeds 2 standard errors at 34 and 37 of the 39 values. More training or a wider θ-network shrinks the
   bias by at most a half. A basis whose curvature can change sign cuts it about
   tenfold.

   The reason, as an inference: a concave log-odds in z cannot follow a survival
   function whose log-odds is convex in its lower tail. The normal's log-odds is such a
   function, since log((1 − Φ(x))/Φ(x)) grows like x²/2 as x → −∞.
4. **On the real labels, Ĝ varies from seed to seed more than its bias.** The per-seed
   θ-averaged Ĝ − G at G = 0.5 ranges from −0.047 to +0.019 across the five seeds for
   the sigmoid basis, and from −0.028 to +0.018 for the convex one, on the Gaussian. So
   on 0/1 labels the five-seed mean cannot resolve a bias of 0.01 (its median standard
   error is 0.007). That is why round 1 found no change: the 0.01 approximation bias of
   round 3 is there, but is hidden by the fits' variability. Each fit's error is mostly
   a shift of the whole curve in θ, because one network is shared across θ. Round 4 of
   the diagnosis does not reduce this variance; the coverage below measures its effect.

## The coverage of the sigmoid basis

The setting is `MonotoneNet("sigmoid")`, otherwise e1's. The table gives the worst
deficit, max over θ of (level − C(θ)), averaged over the five seeds, at the levels 0.68,
0.90 and 0.95. `quantile` and `default` (boosting) are the records of
`../2026-12-06-smooth-pvalue/run.jsonl`, and e1's convex network those of its
`monotone.jsonl`.

| Example | n | quantile | default | convex net (e1) | sigmoid net |
|---|---|---|---|---|---|
| gaussian | 2,000 | 0.150, 0.106, 0.070 | 0.170, 0.108, 0.066 | 0.085, 0.057, 0.033 | 0.071, 0.035, 0.031 |
| gaussian | 10,000 | 0.100, 0.061, 0.049 | 0.079, 0.055, 0.038 | 0.032, 0.017, 0.006 | 0.034, 0.017, 0.013 |
| gaussian | 50,000 | 0.056, 0.036, 0.027 | 0.042, 0.037, 0.035 | 0.025, 0.010, 0.003 | 0.016, 0.003, 0.003 |
| heteroscedastic | 2,000 | 0.161, 0.131, 0.131 | 0.144, 0.111, 0.080 | 0.119, 0.096, 0.056 | 0.081, 0.067, 0.058 |
| heteroscedastic | 10,000 | 0.104, 0.076, 0.049 | 0.095, 0.066, 0.053 | 0.057, 0.042, 0.033 | 0.053, 0.035, 0.028 |
| heteroscedastic | 50,000 | 0.050, 0.037, 0.038 | 0.062, 0.046, 0.033 | 0.045, 0.025, 0.018 | 0.040, 0.032, 0.026 |
| heteroscedastic_2d | 2,000 | 0.214, 0.223, 0.185 | 0.247, 0.148, 0.106 | 0.208, 0.152, 0.094 | 0.177, 0.123, 0.112 |
| heteroscedastic_2d | 10,000 | 0.153, 0.126, 0.094 | 0.167, 0.126, 0.100 | 0.134, 0.102, 0.073 | 0.130, 0.089, 0.069 |
| heteroscedastic_2d | 50,000 | 0.110, 0.065, 0.059 | 0.112, 0.084, 0.064 | 0.082, 0.057, 0.042 | 0.074, 0.048, 0.036 |
| counting | 2,000 | 0.060, 0.063, 0.040 | 0.142, 0.067, 0.027 | 0.074, 0.075, 0.059 | 0.092, 0.056, 0.023 |
| counting | 10,000 | 0.026, 0.028, 0.038 | 0.057, 0.049, 0.030 | 0.084, 0.051, 0.039 | 0.084, 0.026, 0.016 |
| counting | 50,000 | 0.017, 0.023, 0.017 | 0.047, 0.033, 0.020 | 0.056, 0.023, 0.009 | 0.050, 0.023, 0.011 |

Compared with the default at 0.90, the sigmoid network's worst deficit is lower in all 12
cells; compared with the default at 0.68 and 0.95, it is lower in 10 of 12 and 11 of 12.
At 0.68 it is worse on "counting" at 10,000 and 50,000 pairs; at 0.95 on
"heteroscedastic_2d" at 2,000 pairs.

Compared with the convex network, it is lower in 26 of the 36 cells. The convex network
does better at 0.95 on the Gaussian at 10,000 pairs, 0.006 against 0.013. Each entry is a
mean over five seeds, with seed standard deviations of the order of the recorded ones in
`tests/exact_coverage.py` (0.004 to 0.04), so a difference under about 0.01 is not
resolved.

None of the 60 fits was refused. They took 3.3 s on average, against 4.7 s for e1's
network on the same machine, both measured by `run.py`'s timer.

## Issue #30's falsification test

The test is run at n = 10,000 on the four examples, five seeds. It has two criteria.

- **The worst deficit at 0.90.** The candidate must not exceed the default's by more than
  two seed standard deviations. The sigmoid network passes on every example. Its worst
  deficits are 0.017, 0.035, 0.089 and 0.026, against the default's 0.055, 0.066, 0.126
  and 0.049.
- **The mean coverage over the proposal.** It must not fall below nominal by more than
  3√(α(1 − α)/n): 0.014, 0.009 and 0.0065 at 0.68, 0.90 and 0.95.
  - Applied to the five-seed mean, the sigmoid network fails on "gaussian" at 0.68, with
    −0.017.
  - Applied to each fit, 11 of its 60 fit-levels fall below that band, against 3 of 60
    for the default.

A one-fit band does not include the variability of the fit itself (finding 4), so a
learner whose estimate shifts from fit to fit fails it more often. Even so, the network's
fits shift more than boosting's.

**An ensemble.** Averaging the Ĝ of five sigmoid networks with independent
initializations (`net.Ensemble`, fixed before its run) is aimed at that shift. Each
entry below is the mean over five seeds; the "fits below" counts are the fit-levels
below the one-fit band.

| n = 10,000 | sigmoid net, worst at 0.90 | sigmoid net, mean at 0.68 | ensemble, worst at 0.90 | ensemble, mean at 0.68 |
|---|---|---|---|---|
| gaussian | 0.017 | −0.017 | 0.012 | −0.011 |
| heteroscedastic | 0.035 | −0.006 | 0.044 | −0.006 |
| heteroscedastic_2d | 0.089 | −0.008 | 0.095 | −0.009 |
| counting | 0.026 | +0.030 | 0.031 | +0.029 |

The ensemble passes both criteria on the five-seed mean at n = 10,000. On each fit, 7 of
its 60 fit-levels at n = 10,000 fall below the band, against 11 for one network and 3
for the default. Over all three sizes the counts are 17 of 180 for the ensemble, 25 for
one network and 13 for the default; the default's include 4 of the 5 fits of
"heteroscedastic_2d" at 0.68 at 50,000 pairs. The ensemble takes 14.2 s per fit, against
3.3 s for one network and 1.2 s for the default (boosting, already in the package).

## What this settles and what it does not

- **Settled:** e1's convex basis has an approximation bias of about 0.01 in Ĝ. It is
  removed by a basis whose curvature can change sign, and "sigmoid" is the simpler of
  the two.
- **Partly settled:** on 0/1 labels at these sizes, Ĝ's error is dominated by its
  variance from fit to fit, a shift of the whole curve in θ. A five-member ensemble
  reduces its effect on mean coverage; a smoother θ-network is not tried here.
- **Not settled:** the "counting" example at 0.68, where both networks do worse than the
  default.
- **Not settled:** whether the one-fit mean-coverage band of #30's test is the right
  criterion when the fit's own variability is part of the error. The default fails it
  too, on "heteroscedastic_2d" at 50,000 pairs.
- **For Josh (Q-22):** whether the sigmoid network, single or as a five-member ensemble,
  becomes `"pvalue"`'s default learner in place of boosting, given the tables above.
  Until he rules, the default is unchanged.
