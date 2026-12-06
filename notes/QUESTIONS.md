# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-14 (2026-12-06, #51, #62): which identity?

Josh adopted mark B, Source Sans 3 with JetBrains Mono and tagline 1 (round 1, #51), and asked for a second round on the palette (rose and slate, no brown) and the word mark. Round 2 is in `notes/experiments/2026-12-06-identity-board-2/results/` (`palettes.png`, `wordmarks.png`), with its measurements in the README beside it. Pick a palette and a word mark, or ask for other options.

Under the measurement that `tests/test_brand.py` makes, no rose palette reaches its separation bound of 8.0 (the worst cases are ΔE 5.98 to 7.40), because a pale rose fill and the pale gray nominal band nearly merge under protanopia and deuteranopia. No plot draws a nominal band, though `brand.md`'s rules allow one; without it, rose and indigo reaches 9.18 (light) and 9.43 (dark). The bound itself is round 1's best palette rounded down, with no perceptual derivation. The alert of every rose palette reaches 3:1, a graphic's contrast, not 4.5:1.

**Default:** indigo and amber, as `src/fabulous/_brand.py` has it, until you choose. **Recommended:** rose and indigo (Bayes rose, frequentist indigo), with the nominal band removed from the drawing rules and the test, so that the bound of 8.0 stands unchanged, and the alert's contrast floor lowered from 4.5:1 to 3:1; for the word mark, W3 with mark B (L2) in the site's header and README, and W1 where it is small. The reasons, and the cost of rose and slate instead, are in the README.

## Q-13 (2026-12-06, #45): publishing 0.5 to TestPyPI, and who the software's authors are

`release.yml` publishes a tag `v0.5.0` to TestPyPI, but two account settings that only you can change must come first:

1. On TestPyPI, add a pending trusted publisher for the project `fabulous-sbi`: owner `joshspeagle`, repository `fabulous`, workflow `release.yml`, environment `testpypi`.
2. On GitHub, under Settings, Environments, create `testpypi` with yourself as a required reviewer, so that each publish waits for your approval.

The release change (#59) is merged as 7d72ad0. The agents' GitHub access cannot push tags, so tag it yourself, from a clone whose `origin` is `joshspeagle/fabulous`: `git fetch origin && git tag -a v0.5.0 -m "fabulous 0.5.0" 7d72ad0 && git push origin v0.5.0`. Pushed before the two settings exist, the tag's Release run fails at its publish job. GitHub creates the `testpypi` environment on that first run without reviewers, so add yourself to it before you re-run the run's failed jobs. The run then waits for your approval, publishes, and installs the package back from TestPyPI, which is the milestone's acceptance.

`CITATION.cff` lists you as the software's author and credits `lf2i` and its papers as references (DECISIONS #35a). **Default:** keep it so, since the code is a rewrite; the alternative is to list the `lf2i` authors as co-authors of the software.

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
