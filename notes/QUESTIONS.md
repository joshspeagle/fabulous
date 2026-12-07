# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-12 (2026-12-06, #20): should `NeuralQuantile` become the recommended learner for `"quantile"`?

At n = 10,000 the worst local deficit at level 0.90 (mean over five seeds) is
substantially lower for `NeuralQuantile` than for the reference `HistGradientBoostingRegressor`:

| Example | NeuralQuantile | Reference (HGB) |
|---|---|---|
| `GaussianMean` | 0.024 | 0.061 |
| `Heteroscedastic(1)` | 0.030 | 0.076 |
| `Heteroscedastic(2)` | 0.050 | 0.126 |
| `Counting` | 0.027 | 0.028 |

The cost is a median of 28 to 30 s per case against under 1 s (`benchmarks/calibrators/results/10000.jsonl`, PR #31, one thread). A case is simulation, the statistic, three fits (one per level) and the exact evaluation. The fits take nearly all of the neural learner's time, so a fit takes about 28/3 ≈ 9 to 30/3 = 10 s.

The core has no PyTorch (DECISIONS #7), so it cannot be the core default. The options are:
- (a) keep the reference default, and have the docs recommend `NeuralQuantile` when accuracy matters more than time;
- (b) make it `"auto"`'s learner when PyTorch is installed;
- (c) look for a scikit-learn learner that closes the gap (a smoother booster, or an MLP).

**Default: (a).** Behavior then does not depend on what is installed, and (c) becomes an experiment.

**2026-12-07.** The premise changed: PyTorch is a core dependency (DECISIONS #60), so (b)
needs no "when installed". Josh answered "definitely the PyTorch option"; the open point
is whether that means making `NeuralQuantile` the default learner of `"quantile"` now,
at about 10 s per fit against under 1 s, or recommending it in the docs. It is asked
together with Q-22's outcome, which settles the same question for `"pvalue"`.

## Q-24 (2026-12-07, #30): should one averaged network become the default learner of `"pvalue"`?

Q-22's experiment (`notes/experiments/2026-12-07-net-regularization/`) fitted the
monotone network with an exponential moving average of its weights (decay 0.99, with a
warm-up). Against the default learner (boosting), over the four exact examples at 2,000,
10,000 and 50,000 pairs and five seeds:

- its worst deficit at level 0.9 is lower in all twelve cells (at 0.95, in eleven), for example 0.014 against
  0.055 on the Gaussian and 0.073 against 0.126 on the two-parameter heteroscedastic
  example at 10,000 pairs;
- its mean coverage over θ falls below #30's band in 1, 3 and 1 of 60 cells, against 2,
  3 and 8;
- the averaging divides the fit-to-fit spread of the estimated p-value by about 4, more
  than a five-member ensemble can, so one fit replaces the ensemble;
- it takes longer: a median of 1.9 s against 0.5 s at 10,000 pairs, though the two
  were timed in different runs on a machine whose load varied;
- at 2,000 pairs it is slightly behind the unaveraged network (by 0.007 to 0.017).

The options are: (a) make it the default learner of `"pvalue"`; (b) keep boosting as the
default and offer the network as a documented choice; (c) more experiments first.

**Default: (b),** until Josh rules, since the default's change moves every user's numbers.
If (a), the same question for `"quantile"` (Q-12) would be settled by the same kind of
evidence for a quantile network with averaging.

## Q-25 (2026-12-07, #107): should `"quantile"` offer averaged fits?

The cross-fitted CQR experiment (`notes/experiments/2026-12-07-crossfit-cqr/`) found
that CV+ CQR lowers `"quantile"`'s worst local deficit in 26 of 27 cells, resolved in 15,
and that most of that comes from averaging its five fits, not from covering more. The
five fits' mean alone, with no conformal shift and so no finite-sample guarantee, lowers
the worst deficit in 25 of 27 cells, resolved in 9 and resolved higher in 1, at five fits'
cost.

The options are: (a) add CQR in its CV+ form only, as DECISIONS #66 ruled, and leave
`"quantile"` as it is; (b) also give `"quantile"` an option to average K fold fits;
(c) average by default.

**Default: (a).** CV+ gives the averaging with a guarantee, so averaged fits without one
add an option whose gain is resolved in a third of the cells.
