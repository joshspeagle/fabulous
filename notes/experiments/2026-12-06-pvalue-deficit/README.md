# Why `"pvalue"` covers less locally than `"quantile"` (issue #104)

At the same budget, the default `"pvalue"` calibrator had a larger worst local coverage
deficit than `"quantile"`, and a mean coverage below nominal. This folder holds two
experiments: e1 searched for the cause, and e2, run by an agent that had not seen e1,
tried to refute e1's findings from the package's code alone and extended them to other
budgets and to a discrete statistic. Each folder holds its scripts, raw records (`.jsonl`
or `.json`) and printed results (`.out`).

**How to read these results.** The worst deficit over a θ grid is not expected to reach
zero at a finite budget: the local coverage error has a standard deviation of about
√(α(1 − α)/m) for m effective local pairs, and the worst of many grid points lies a few
standard deviations out (spec §2.2). The comparisons below are therefore comparative
(which construction errs less at the same budget) and mechanistic (what makes one err
more), not pass or fail against an absolute target. The mean coverage, averaged over the
proposal, is held to a band of ±3√(α(1 − α)/n), the Monte Carlo spread of a mean over n
calibration pairs.

## Setup

Commit 66d4caf (e1) and 53f6f03 (e2), whose package code is the same for `"pvalue"`;
Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, SciPy 1.18.1, PyTorch 2.15 (CPU), one
thread per fit on a shared 4-core machine. Run each script from the repository root with
`OMP_NUM_THREADS=1 PYTHONPATH=src:. python <script>`.

Coverage is exact: each model gives the law of its statistic at θ, so the local coverage
of a fitted calibrator on a 200-point θ grid (900 in 2-D) is computed with no Monte Carlo
error, as in `tests/exact_coverage.py`. A set is "disconnected" when it has more than
one run of accepted points on a fine θ grid, for fixed test observations. The exact
Neyman sets of these models are connected in 1-D. In 2-D the count of runs along a
flattened 30 × 30 grid has no meaning (it counts the exact sets as 98 to 100%
disconnected), so no 2-D share is reported.

## e1: the cause (GaussianMean, Heteroscedastic in 1-D and 2-D; n = 10,000)

Variants each change one thing against the default on the same calibration sets: the
number and placement of the cutoffs τ, the classifier's leaves, bins, learning rate and
early stopping, isotonic recalibration, early stopping on held-out whole pairs
("groupES"), and two learners smooth in (τ, θ): scikit-learn's `MLPClassifier` and a
PyTorch network monotone in τ. Five seeds (0 to 4), and 20 (0 to 19) to confirm.

Worst deficit at level 0.90, mean (sd) over 20 seeds; disconnected share at 0.68 / 0.90
/ 0.95 (`round3.out`, `round4.out`):

| variant | Gaussian worst | Heteroscedastic worst | 2-D worst (5 seeds) | disconnected, Gaussian | disconnected, Heteroscedastic |
|---|---|---|---|---|---|
| quantile | .064 (.017) | .079 (.016) | .126 (.014) | .24 / .34 / .41 | .18 / .28 / .40 |
| pvalue, default | .102 (.017) | .137 (.043) | .285 (.074) | .54 / .56 / .53 | .40 / .47 / .52 |
| pvalue, groupES | .061 (.018) | .075 (.022) | .105 (.030) | .14 / .14 / .21 | .15 / .22 / .33 |
| pvalue, MLP | .029 (.018) | .017 (.013) | .051 (.029) | 0 / 0 / 0 | 0 / 0 / 0 |
| pvalue, monotone network | .020 (.013) | .038 (.016) | .102 (.026) | 0 / 0 / 0 | 0 / 0 / 0 |

The default early-stops on a random 10% of the augmented rows, but each pair contributes
its rows at several cutoffs τ, all sharing the pair's statistic, so nearly every
validation row has siblings in training and the validation loss rewards memorizing each
pair. Over seeds 0 to 19 the default runs 141 to 500 boosting iterations in 1-D
(Heteroscedastic reaches the cap of 500) and 500 in 2-D, against 85 to 219 and 126 to
195 with groupES; the ranges overlap, but the default stops later
(`round1.jsonl`, `round2.jsonl`). Ten cutoffs, which add siblings, and no early stopping
make the deficit larger; 20 cutoffs do on Gaussian, not on Heteroscedastic (.139
against .149, `round1.out`). groupES alone removes the gap to `"quantile"` in e1, at 0.54
to 0.87 of the default's cost. More cutoffs or stratified cutoffs under groupES change
little. Ĝ at the exact cutoff has a mean bias of at most 0.007 at 0.90, with a spread
over θ of 0.02 to 0.04 (0.05 to 0.075 at 0.68), so most of the local deficit is
variance in θ; the mean coverage, 0.011 below nominal on Gaussian over 20 seeds
(`round2.out`), shows a bias too.

## e2: an independent test (GaussianMean, Heteroscedastic, Counting; n = 2k, 10k, 50k)

e2 tested e1's claims with its own code (`common.py`, `run.py`), five seeds (100 to
104), a criterion at 0.90 stated before the runs (groupES's mean worst deficit within
twice the paired standard error of quantile's, about a 95% paired test; mean coverage in
the band; cost at most 1.2 times the default's, a margin chosen so that a fix is not
paid for by a much slower fit), and a direct test of the mechanism (`leak.py`): 500 rounds without early
stopping, tracking the held-out loss against the loss on a fresh calibration set.

**The mechanism is reproduced.** With a random-row holdout the held-out loss bottomed at
rounds 228 to 500, the fresh loss at rounds 93 to 141 (9 of 9 cases); with a whole-pair
holdout it bottomed at rounds 81 to 154. Leaves of 250 rows, which give each leaf the
pairs a `"quantile"` leaf has, close much less of the gap, so the effect is mostly late
stopping. `"quantile"` fits one row per pair, so its row holdout is already a pair
holdout.

Worst deficit at 0.90, mean (sd) over 5 seeds, with the disconnected share at 0.90 in
brackets (`analyze.out`):

| model, n | quantile | pvalue, default | pvalue, groupES | pvalue, MLP |
|---|---|---|---|---|
| Gaussian 2k | .092 (.036) [.47] | .206 (.043) [.89] | .097 (.047) [.40] | .028 (.025) [0] |
| Gaussian 10k | .069 (.013) [.51] | .113 (.065) [.58] | .064 (.017) [.30] | .015 (.007) [0] |
| Gaussian 50k | .034 (.007) [.35] | .067 (.015) [.50] | .035 (.007) [.21] | .012 (.013) [0] |
| Heteroscedastic 2k | .159 (.035) [.45] | .254 (.052) [.87] | .098 (.029) [.50] | .064 (.022) [0] |
| Heteroscedastic 10k | .083 (.015) [.50] | .137 (.025) [.70] | .095 (.033) [.35] | .031 (.009) [0] |
| Heteroscedastic 50k | .035 (.002) [.37] | .065 (.010) [.48] | .056 (.017) [.29] | .025 (.011) [0] |
| Counting 2k | .044 (.015) [.84] | .257 (.058) [.87] | .099 (.051) [.31] | .065 (.036) [0] |
| Counting 10k | .025 (.013) [.85] | .152 (.017) [.90] | .083 (.047) [.20] | .073 (.027) [0] |
| Counting 50k | .014 (.004) [.89] | .075 (.016) [.68] | .063 (.021) [.26] | .054 (.017) [0] |

The default `"pvalue"`'s mean coverage is outside the band in every case but Counting
at 50k. groupES's is inside it except on Gaussian at 50k (−0.0041 against ±0.0040), and
the MLP's except on Heteroscedastic at 50k (−0.0053) and Counting at 50k (+0.0078). The
pre-stated criterion fails for groupES at Heteroscedastic 50k (+0.021 above quantile,
paired se .008), at Counting 10k and 50k, and on the mean band at Gaussian 50k; it holds
in the other five cases. On Counting,
`"quantile"` is conservative on average (+0.024 to +0.030), from the projection of its
critical values onto the statistic's support (spec §7.2), which favors it in this
comparison. groupES costs 0.39 to 0.89 of the default's CPU time.

## What the evidence supports

* **Shown, on these models: the row-level early-stopping split is the main cause of the
  default `"pvalue"`'s excess local error and of its mean under-coverage.** Holding out
  whole pairs removes most of the gap at 2k and 10k on the continuous models, at lower
  cost, and brings the mean coverage into its band in all but one case.
* **Shown: holding out pairs is not the whole story.** A gap to `"quantile"` remains at
  50k on Heteroscedastic and at 10k and 50k on Counting (at 2k it is within 2 SE). A held-out pair's statistic
  still appears as a cutoff in its neighbors' rows, a partial leak that e2 names but did
  not measure.
* **Shown: learners smooth in (τ, θ) give connected sets and the smallest worst deficit
  on the continuous models in 1-D,** 0.2 to 0.7 of `"quantile"`'s, at 1.1 to 2.7 times
  the default's cost (once 4.5 for the monotone network, in a 5-seed run); in 2-D the
  monotone network's is 0.8 of `"quantile"`'s. The MLP's sets are connected but for 1%
  at 0.95 on Heteroscedastic 2k. On Counting the MLP errs more than `"quantile"`. Each
  smooth learner had one setting, fixed before the runs (the MLP 64 × 64 for 20
  epochs), not tuned.
* **Shown: disconnected sets come from the boosted-tree learners tested,** not from
  `"pvalue"` alone: `"quantile"`'s default learner disconnects 18 to 95% of its sets
  across levels (28 to 89% at 0.90), the exact sets none in 1-D.
* **Not tested:** tuned smooth learners (one setting each, fixed before the runs), other
  holdout fractions, CatBoost, a randomized p-value on Counting, the 2-D connectivity of
  sets, the package's own `confidence_sets` path, and piecewise-constant learners other
  than histogram boosting.

## For the implementation

scikit-learn's `HistGradientBoostingClassifier.fit` takes `X_val` and `y_val` from
version 1.7; the package's floor is 1.5. A pair holdout therefore needs either a floor
of 1.7 or a manual split, which fits on 90% of the pairs and stops at the iteration with
the least loss on the other 10%.
