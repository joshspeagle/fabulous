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
