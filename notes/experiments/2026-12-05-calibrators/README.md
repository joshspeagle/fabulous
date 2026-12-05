# Calibrator benchmarks (issue #4)

Which calibrator should be the default of a core that depends only on NumPy, SciPy,
scikit-learn and matplotlib (DECISIONS #7)? Each experiment is a folder with its scripts,
raw records and summaries; the docstring of each script states its question, design and
result. Run from the experiment's folder with `PYTHONPATH=<repo>/src:. bash run_all.sh`
on a checkout of the commit named below (the scripts import the inherited `lf2i` code).

**How to read these results.** The pass thresholds below (a worst-case deficit of 0.03)
were set before the runs but were not derived from theory, and theory does not expect a
learned calibrator to meet them at these budgets: the local coverage error has standard
deviation about √(α(1 − α)/m) for m effective local points, and the worst of many grid
points sits a few standard deviations out (spec §2.2). "Fails the test" below therefore
means "is larger than an arbitrary threshold", not that the method is wrong. What the
experiments establish is comparative (which learner is more accurate and faster) and
qualitative (mean coverage is unbiased; local error shrinks with n; discrete statistics
need the projection of spec §7.2).

## e1: learners for critical values and amortized p-values

Commit 1f6f54b; Python 3.13.18, scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.3, CatBoost
1.2.10, PyTorch 2.15 (CPU); one thread per fit, three concurrent workers on a shared
4-core Intel Xeon at 2.1 GHz. About 65 CPU-minutes.

**Design.** Four models with a closed-form law of T ∣ θ, so the local coverage of a
fitted calibrator is computed exactly on a θ grid, with no Monte Carlo error:

* M1: X ~ N(θ, 1), θ ∈ [−5, 5], T = (X − θ)².
* M2: as M1 with σ(θ) = 0.3 + 0.2∣θ∣.
* M3: θ ∈ [−3, 3]², heteroscedastic in both coordinates, T = ‖X − θ‖².
* M4: X ~ Poisson(1 + 4θ), θ ∈ [0, 5], T the likelihood-ratio statistic (discrete).

Further details:

* **Proposal and grid.** The proposal is uniform on the box. The grid has 200 points in 1-D and 30 × 30 in 2-D.
* **Sizes and seeds.** Calibration sizes n = 2,000, 10,000 and 50,000; 5 seeds. All candidates share one calibration set per (model, n, seed).
* **Evaluator check.** `check_evaluator.py` checks the exact evaluator against direct simulation.

**Pre-registered falsification test.** A candidate is disqualified as the default if, at
n = 10,000 and level 0.90, its worst-case local deficit (nominal minus the minimum
coverage over the grid), averaged over seeds, exceeds 0.03 on M2 or M3, or its fit
exceeds 60 s at n = 50,000.

**Result: every general-purpose candidate fails.** Worst-case deficit at 0.90 and
n = 10,000, mean (sd) over seeds:

| Candidate | M1 | M2 | M3 | M4 | fit at 50k (s) |
|---|---|---|---|---|---|
| split conformal | −.002 (.003) | .176 (.005) | .301 (.004) | .165 (.032) | <0.1 |
| partition conformal | .010 (.008) | .107 (.017) | .209 (.011) | .116 (.017) | <0.1 |
| sklearn HGB quantile, defaults | .131 (.018) | .141 (.023) | .238 (.019) | .210 (.084) | 0.8 |
| sklearn HGB quantile, fixed regularized setting | .036 (.021) | .067 (.012) | .114 (.012) | .164 (.070) | 1.3 |
| CatBoost quantile (`lf2i` default, no CV search) | .092 (.024) | .110 (.024) | .746 (.166) | .192 (.091) | 11.0 |
| `lf2i` neural quantile regression | .016 (.012) | .041 (.020) | .069 (.023) | .143 (.133) | 76 |
| HGB classifier monotone in τ, k-NN augmentation (p-values) | .071 (.022) | .133 (.027) | .298 (.126) | .131 (.060) | 2.1 |
| `lf2i` neural parametric CDF (p-values) | – | .167 (.014) [3 seeds] | .170 (.021) [3 seeds] | – | >400 |
| linear quantile regression on quadratic features | .004 (.006) | .024 (.005) | .027 (.004) | .129 (.012) | – |

The fixed regularized setting is learning rate 0.05, 500 iterations, 15 leaves, at least
50 samples per leaf, and early stopping.

Only the linear quantile regression passes. Its features nearly contain the true
quantile, so it is a parametric floor, not a general default. Full tables, including
levels 0.68 and 0.95, interior deficits, bias, set size and crossing rates, are in
`e1/tables.out` and `e1/summarize.out`.

**What the evidence shows.**

* **Mean coverage is nearly unbiased.** At 10k, mean bias is within 0.02 of zero for
  every candidate except the neural CDF. The worst case over the grid is set by local
  estimation noise. A smoother setting chosen post hoc lowers it (M2 0.048 and M3 0.099
  over 10 seeds) but still fails.
* **The tuned HGB quantile regressor beats CatBoost.** Its worst-case deficit is lower
  on all four models, by 1.5 to 6.5 seed sds, and its fit is 5 to 8 times faster at 50k.
  CatBoost fails at the corners of M3: coverage 0.68 at nominal 0.90 at θ = (−3, −3).
* **The inherited neural parametric CDF is anti-conservative almost everywhere.** Its
  mean bias at 0.90 is −0.114 on M2. 99–100% of grid points under-cover by more than
  0.02, and its sets are 0.76 the oracle's size.
* **Augmented-classifier p-values are less locally accurate.** Their deficit is about
  twice that of the tuned quantile regressor on M2 and M3 at a fixed level.
* **Split conformal behaves as theory predicts.** It is exact on M1, whose law does not
  depend on θ, and fails by 0.18 to 0.30 on M2 and M3.
* **Discrete statistics are hard for every method.** On M4 the deficit is 0.11 to 0.21,
  concentrated near θ = 0. A cutoff fitted just below a support point loses a whole atom
  of probability.
* **`lf2i`'s conditional cutoff resampling is in effect marginal** (inventory D-27,
  `e1/lf2i_augment_check.py`). The Spearman correlation of ∣θ∣ with the drawn cutoff is
  −0.004, against 0.39 in the data.

**Not tested:**

* CatBoost with `lf2i`'s cross-validation search;
* parameter dimension above 2;
* nuisance parameters;
* non-uniform proposals;
* statistics from real neural models;
* anything at 50k for the neural CDF.

## e2: local conformal correction and discrete round-up

Same harness and versions as e1, which it imports unchanged. Its `base` records equal
e1's exactly. Pre-registered in `e2/hypothesis.md` before any run. About 3 CPU-minutes.

**Question.** Does a split local conformal correction of the tuned HGB quantile
regressor bring the worst-case deficit under e1's test? The test adds one condition:
sets at most 1.15 times the oracle's. The correction fits on one half and computes
scores on the other, localized by the k nearest held-out θ (k = 200, 500), by honest
tree leaves, or as a normalized score.

**Result: refuted.** Worst-case deficit at 0.90 and n = 10,000, M2 / M3:

| Candidate | M2 / M3 |
|---|---|
| base | 0.067 / 0.114 |
| fit half only | 0.094 / 0.132 |
| corrections | 0.071 to 0.095 / 0.107 to 0.129 |

Halving the data costs about as much as the correction recovers. On M1 the corrections
make the deficit worse (0.036 to 0.059–0.072).

**Positive result: rounding up for discrete statistics.** Rounding each cutoff up to the
next support point of the statistic, at the same θ and over the calibration
observations, helps on M4. At 0.90 the worst deficit drops from 0.164 to 0.039 at
n = 10,000, and from 0.125 to 0.011 at n = 50,000. Sets are 3.4% larger than the
oracle's. Adopted as spec S15.

**Not tested:**

* cross-conformal corrections that use all n;
* corrections on a smoother or bagged base;
* other values of k.

## e3: fabulous's calibrators (milestone 3.5)

Commit c262ffa plus the changes of issue #19 (pull request #29); Python 3.13.18,
scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.3; one thread per fit, four concurrent
workers on a 4-core Intel Xeon at 2.1 GHz. `e3/record.py` imports the computation of
`tests/test_calibration_coverage.py`, so this record is the slow tests' own; `summary.out`
holds every table.

**Question.** Does `fab.Calibrator` with its default learners reproduce e1 and e2 where
the models coincide, and what deficits do the slow tests guard?

**Design.** `GaussianMean(1)` with the exact Waldo statistic, θ from its N(0, 2²) prior and
a grid of 200 points on [−4, 4]; `Heteroscedastic(1)`, e1's M2; `Heteroscedastic(2)` on
[−5, 5]² with a 30 × 30 grid, wider than e1's M3; `Counting`, e1's M4, with the projection
of spec §7.2. Methods `"quantile"` and `"pvalue"`; n = 2,000, 10,000 and 50,000; five
seeds; the exact coverage at each grid point.

**Result.** Worst deficit at 0.90 and n = 10,000, mean (sd) over seeds:

| Example | quantile | pvalue | e1/e2 reference |
|---|---|---|---|
| GaussianMean(1) | .061 (.013) | .100 (.012) | none |
| Heteroscedastic(1) = M2 | .076 (.013) | .149 (.058) | .067 (.012), .133 (.027) |
| Heteroscedastic(2) | .126 (.014) | .285 (.074) | none (M3 is on [−3, 3]²) |
| Counting = M4 | .028 (.014) | .149 (.031) | .039 (.033) rounded, .131 (.060) |

On the shared models the implementation agrees with e1 and e2 within their seed
standard deviations.

* **Mean coverage of `"quantile"` is nominal.** Averaged over the proposal, it is within
  0.86 of the tolerance 3√(α(1 − α)/n) of the level at n = 50,000 in every seed. On
  `Counting` it is conservative by 0.016 to 0.078, the atoms a non-randomized test
  includes.
* **`"pvalue"` under-covers on average at moderate n.** Its mean coverage is 0.004 to
  0.025 below nominal at 10,000 and at most 0.010 below at 50,000. Its
  classifier is calibrated on average over the cutoffs it was trained at, not at a fixed
  level, so no theory makes these errors cancel. The local deficits of `"pvalue"` are
  also about twice those of `"quantile"`, as in e1. Both support `"auto"` choosing
  `"quantile"` when levels are known (S6).
* **Both are consistent.** The worst deficit at 50,000 is below that at 2,000 for every
  example, method and level. On `Counting`, consecutive sizes can differ by less than
  the seeds' spread.

**Not tested:**

* other learners;
* p > 2;
* non-uniform proposals other than GaussianMean's prior.
