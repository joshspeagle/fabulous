# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-21 (2026-12-06, #117): PyTorch in the core?

You ruled that the smooth learners are built on PyTorch (DECISIONS #59). For a smooth learner to be the default, PyTorch must become a core dependency, which reverses DECISIONS #7 ("yes, for now").

- (a) PyTorch in the core, with the network the default of `"pvalue"` and `"quantile"`, once it passes the experiments.
- (b) PyTorch stays an extra; `"auto"` picks the network when PyTorch is installed and boosting otherwise.

**Default:** (b) until the network is ready, because nothing yet needs the core change. Then ask again with the evidence.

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
