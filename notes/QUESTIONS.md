# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-19 (2026-12-06, #55): should the simplest call get the quantile calibrator?

Without `levels`, `"auto"` picks `"pvalue"`, which learns the statistic's distribution
at every level at once. Experiment e3 measured it against `"quantile"`, which learns one
critical value per level: at level 0.90 and n = 10,000, the worst local deficit on
`GaussianMean` is 0.100 for `"pvalue"` against 0.061 for `"quantile"`, and the mean
coverage of `"pvalue"` is 0.004 to 0.025 below nominal across the four examples, where
that of `"quantile"` is nominal. The tutorial measured the same gap at n = 5,000: local
coverage of 0.71 to 0.76 at the worst points without `levels`, 0.82 or more with them.
So `fab.Calibrator(posterior).fit(theta, x)`, the shortest call, gets the weaker method.
**Default:** keep `"auto"` as it is, and pass `levels` in the README and every tutorial,
with a sentence saying why. The alternative gives `levels` a default, such as 0.68, 0.9
and 0.95, so that `"auto"` always picks `"quantile"`, and `confidence_sets` at any other
level raises with a message naming `levels`; the cost is that a level not chosen at fit
needs a refit.

## Q-16 (2026-12-06, #70): one order for (θ, x) pairs?

`Calibrator.fit`, `coverage` and the model protocols (`log_prob(theta, x)`) take θ first;
`Statistic(fn)`, `Statistic.paired`, `hpd_indicators` and `examples.evaluate` take x
first, following the notation λ(x; θ). Passing `posterior.log_prob` to `Statistic` swaps
the arguments silently: the sets stay valid, since any statistic gives valid sets, but in
the audit's probe they were 55% larger. **Default:** keep both orders and document them
at each signature, since x-first follows the theory's notation and changing it breaks
every custom statistic. The alternative is θ-first everywhere, which matches `sbi` and
`fit` and removes the trap, at the cost of a breaking change before 1.0.

## Q-17 (2026-12-06, #70): a default grid?

`confidence_sets(x, grid, level)` requires a grid. A default could be a regular grid
over the range of the calibration θ, recorded at `fit`, which would make the quickstart
one argument shorter. **Default:** keep the grid required. A grid inferred from the
calibration θ clips any set that reaches past the proposal's support, and the clipping
would be silent; a required grid makes the user state where sets are built.

## Q-18 (2026-12-06, #70): `Calibrator(posterior)`?

`Calibrator` takes a statistic. It could also take a posterior and wrap it in
`LogPosterior`, as `sbi` users would expect, with plain callables still requiring
`Statistic(fn)` so that the dispatch never guesses. **Default:** accept it, since the
workflow should start from the model the user already has, in one line, as in `sbi`: an
object recognized as a posterior is wrapped in `LogPosterior`, a statistic is used as it
is, and anything else raises with a message that names `Statistic(fn)`. The choice of
statistic still shows in `calibrator.statistic_`. The alternative keeps the statistic
explicit, so that the choice that sets the power is always written.

## Q-13 (2026-12-06, #45): publishing 0.5 to TestPyPI

`release.yml` publishes a tag `v0.5.0` to TestPyPI, but two account settings that only you can change must come first:

1. On TestPyPI, add a pending trusted publisher for the project `fabulous-sbi`: owner `joshspeagle`, repository `fabulous`, workflow `release.yml`, environment `testpypi`.
2. On GitHub, under Settings, Environments, create `testpypi` with yourself as a required reviewer, so that each publish waits for your approval.

The release change (#59) is merged as 7d72ad0. The agents' GitHub access cannot push tags, so tag it yourself, from a clone whose `origin` is `joshspeagle/fabulous`: `git fetch origin && git tag -a v0.5.0 -m "fabulous 0.5.0" 7d72ad0 && git push origin v0.5.0`. Pushed before the two settings exist, the tag's Release run fails at its publish job. GitHub creates the `testpypi` environment on that first run without reviewers, so add yourself to it before you re-run the run's failed jobs. The run then waits for your approval, publishes, and installs the package back from TestPyPI, which is the milestone's acceptance.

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
