# Where the monotone network's Ĝ goes wrong (issue #30)

Josh ruled that the smooth learners run on PyTorch (DECISIONS #59). The candidate is e1's
MonotoneNet (`../2026-12-06-pvalue-deficit/e1/smooth.py`). Its `"pvalue"` sets lowered
the default's worst deficits on the continuous examples, by half or more on the Gaussian
and by up to 46% on the heteroscedastic ones (in one cell not at all) (`../2026-12-06-smooth-pvalue/README.md`),
but under-cover on average at 0.68. This experiment measures where the network's estimate Ĝ(τ ∣ θ) departs from the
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

The findings are listed in the order their runs were made; `diagnose.py` labels its
variants by those runs. Each figure below is a mean over the five seeds, and G = 0.68 and
0.32 stand for the nearest values of the u grid, u = 0.325 and 0.675.

1. **On the real 0/1 labels, no change of the network lowers the bias.** e1's network
   puts Ĝ about 0.006 too high at G = 0.68 and about 0.011 to 0.014 too low at G = 0.32.
   With these changes the mean |bias| over u stays between 0.006 and 0.012, though its
   shape changes (with "both", Ĝ is too low at G = 0.68 as well):
   - another basis ("both", convex and concave terms; or "sigmoid");
   - 200 epochs with patience 20;
   - 64 knots, wide or narrow.

   Turning the weight decay off changes no record by more than 2 × 10⁻⁵: at 10⁻⁴ it is
   inert, so that run tested nothing (`diagnose.out`, `diagnose2.out`, `diagnose3.out`).
   Finding 4 shows that these five-seed means do not resolve a bias of this size.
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
   | convex, 200 epochs, patience 20 | 0.0044 | 0.0112 | 0.0031 | 0.0078 |
   | convex, 256 units | 0.0048 | 0.0115 | 0.0040 | 0.0091 |
   | both | 0.0007 | 0.0018 | 0.0018 | 0.0032 |
   | sigmoid | 0.0005 | 0.0017 | 0.0012 | 0.0028 |

   On the Gaussian and the heteroscedastic example respectively, the convex basis's
   bias has the same sign in all five seeds at 32 and 36 of the 39 values of u. It
   exceeds 2 standard errors of the seed mean at 34 and 37 of them, and up to 25 and 31.
   More training or a wider θ-network shrinks the mean |bias| by 16% to 54%. A basis
   whose curvature can change sign shrinks it 8 to 11 times on the Gaussian and 4 to 6
   times on the heteroscedastic example. A residual remains there: with "sigmoid",
   mean |bias| 0.0012, of one sign in all five seeds at 24 of the 39 values of u.

   The reason, as an inference: a concave log-odds in z cannot follow a survival
   function whose log-odds is convex in its lower tail. The normal's log-odds is such a
   function, since log((1 − Φ(x))/Φ(x)) grows like x²/2 as x → −∞.
4. **On the real labels, Ĝ varies from seed to seed more than its bias.** On the
   Gaussian, the per-seed θ-averaged Ĝ − G at G = 0.5 ranges from −0.047 to −0.002
   across the five seeds for the sigmoid basis, and from −0.028 to +0.018 for the
   convex one. The median over u of the seed standard deviation of the θ-averaged bias
   is 0.017 for the sigmoid basis on both examples, against 0.008 and 0.005 for the
   default. So on 0/1 labels the five-seed mean does not resolve a bias of 0.01 (its
   median standard error is 0.007).

   As an inference, this would explain why finding 1 found no change: the approximation
   bias of finding 3 would be there, hidden by the fits' variability. The records hold
   only θ-averaged summaries. On the Gaussian, a fit's θ-averaged |bias| is a median 94%
   to 97% of its θ-averaged |error|, so its error has one sign across most θ: a shift of
   the curve rather than noise around it. That is 67% to 75% on the heteroscedastic
   example. Why the fits shift is not tested here.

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

Each entry is a mean over five seeds, and the seed standard deviations of the sigmoid
network's worst deficits reach 0.05, so only part of these differences is resolved.
Against the default, at least 20 of the 33 lower cells are lower by more than two standard
errors of the difference. Against the convex network the sigmoid network is lower in 26
of the 36 cells, but only 3 of them by more than two standard errors (unpaired), so the
two networks' coverage is not told apart. The convex network does better at 0.95 on the
Gaussian at 10,000 pairs, 0.006 against 0.013.

None of the 60 fits was refused. At 10,000 pairs a fit took 1.6 s by `run.py`'s timer.
The default's and the convex network's timings come from other runs, under another
load, and are not compared here.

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

A one-fit band does not include the variability of the fit itself, so a learner whose
estimate shifts from fit to fit fails it more often. The network's fits shift two to
three times as much as boosting's (finding 4).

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
for the default. Over all three sizes, each fit against the band of its own n, the
counts are 16 of 180 for the ensemble, 23 for one network and 13 for the default; the
default's include 4 of the 5 fits of "heteroscedastic_2d" at 0.68 at 50,000 pairs.
These counts are small, and their differences are not tested. At 10,000 pairs a fit of
the ensemble took 7.4 s, against 1.6 s for one network, in the same run.

## What this settles and what it does not

- **Settled:** e1's convex basis has an approximation bias of about 0.01 in Ĝ. A basis
  whose curvature can change sign reduces it 4 to 11 times, and "sigmoid" is the simpler
  of the two.
- **Not settled:** on 0/1 labels at these sizes, Ĝ's error is dominated by its variance
  from fit to fit. A five-member ensemble appears to reduce its effect on mean coverage;
  why the fits shift, and whether a smoother θ-network would help, is not tested.
- **Not settled:** the "counting" example at 0.68 at 10,000 and 50,000 pairs, where both
  networks do worse than the default.
- **Not settled:** whether the one-fit mean-coverage band of #30's test is the right
  criterion when the fit's own variability is part of the error. The default fails it
  too, on "heteroscedastic_2d" at 50,000 pairs.
- **For Josh (Q-22):** whether the sigmoid network, single or as a five-member ensemble,
  becomes `"pvalue"`'s default learner in place of boosting, given the tables above.
  Until he rules, the default is unchanged.
