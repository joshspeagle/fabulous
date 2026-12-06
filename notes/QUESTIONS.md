# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-23 (2026-12-06, #107): should conformalized quantile regression enter the API?

CQR (Romano, Patterson and Candès 2019) shifts a `"quantile"` fit from half the pairs
by a conformal quantile of the scores on the other half. On the exact examples
(`notes/experiments/2026-12-06-cqr/README.md`):

- It does give mean coverage at the nominal level in finite samples. On the three
  examples where that measure is sound, the uncorrected half fit falls below the
  3√(α(1 − α)/n) band in 14 of 135 fit-levels, CQR in 3.
- It does not lower the worst local deficit, which is what the package's sets are
  judged by. From 10,000 pairs on it is never lower than `"quantile"` on all pairs,
  and higher by more than two paired standard errors in 2 of 6 cells. An example: on
  "heteroscedastic_2d" at 10,000 pairs, at 0.90, it is 0.159 against 0.111. As an
  inference, its local shape comes from half the data.
- Its Mondrian form, a shift per learned cell, does not change this.

The options:
- (a) Not yet. Try cross-fitted CQR, which uses all pairs for the shape, as a follow-up
  experiment.
- (b) Add `"cqr"` as a method for its marginal guarantee.
- (c) Drop it.

Recommended default: (a). The rename of `"conformal"` in #107 is a separate breaking
change and waits for your review in its own pull request.

## Q-22 (2026-12-06, #30): a monotone network as `"pvalue"`'s default learner?

The PyTorch network of #30 lowers the default's worst local deficits in most cells, but
its fits vary more. The evidence is in `notes/experiments/2026-12-06-monotone-net/README.md`.

e1's network had an approximation bias of about 0.01 in Ĝ. Its basis makes the log-odds
concave in z, the Gaussianized cutoff, and as an inference this is the cause. A sigmoid
basis reduces the bias 4 to 11 times. At n = 10,000, five seeds, the worst deficit at
0.90 is:

| Example | Sigmoid net | Ensemble of five | Default (boosting) |
|---|---|---|---|
| `GaussianMean` | 0.017 | 0.012 | 0.055 |
| `Heteroscedastic(1)` | 0.035 | 0.044 | 0.066 |
| `Heteroscedastic(2)` | 0.089 | 0.095 | 0.126 |
| `Counting` | 0.026 | 0.031 | 0.049 |

The cost is in mean coverage, which falls below nominal by more than 3√(α(1 − α)/n)
in more fits:
- one network: 11 of 60 fit-levels at n = 10,000 (five-seed mean −0.017 at 0.68 on the
  Gaussian, outside the band);
- the ensemble: 7 of 60 (−0.011, inside);
- the default: 3 of 60.

At 10,000 pairs a fit takes 1.6 s for one network and 7.4 s for the ensemble; the
default's timing is from another run and is not compared.

- (a) Keep boosting as the default, with the code unchanged; the networks stay in the
  experiment.
- (b) Make the five-member ensemble the default.
- (c) First try to reduce the fit-to-fit shift, with a smoother θ-network or more
  members, then decide between (a) and (b).

Recommended default: (c). The ensemble passes #30's test on the five-seed mean, but its
per-fit excess over the default deserves one more round. Until you answer, work
continues on (c), and the package keeps (a) meanwhile.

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
