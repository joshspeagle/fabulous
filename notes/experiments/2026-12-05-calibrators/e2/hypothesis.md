# e2 pre-registration: local conformal correction of HGB quantile regression

Written 2026-12-05 before any e2 run. Not edited afterwards. Any later choice is labeled post hoc in the report.

## Hypothesis

In e1, `hgb_qr_tuned` was nearly unbiased in mean coverage, but its worst-case local deficit was large: 0.067 on M2 and 0.114 on M3 at n = 10k and level 0.90.

The hypothesis is that a split, local conformal correction of its quantiles brings the worst-case deficit to at most 0.03 on M2 and M3, without inflating the sets. The correction uses scores on a held-out half, localized by the k nearest held-out θ or by honest tree leaves.

The predicted mechanism is that the coverage error of a local conformal quantile from k scores has sd of about √(q(1−q)/k): 0.021 for k = 200 and 0.013 for k = 500 at q = 0.9. Its bias comes from the variation of the score's law within the neighborhood.

Prediction:
- kNN with k = 500 passes on M2 and is borderline on M3.
- k = 200 fails on variance.
- The normalized score is the most stable of the three, because it removes most of the θ-dependence of the score's scale.
- The tree correction is too coarse on M3. On M2 it is similar to kNN with k = 500.

## Harness

- e1's `calib_bench.py` is imported unchanged: models M1 to M4, grids, exact coverage, seeds `SeedSequence([20261205, model_index, n, seed])`, and the `hgb_qr_tuned` setting.
- Levels 0.68, 0.90, 0.95. Task (a) only: critical values.
- Single-threaded.
- Seeds:
  - 0 to 4 at n = 2,000 and n = 10,000;
  - 0 and 1 at n = 50,000.

## Candidates

All split candidates use the same random half split and the same HGB fits for a given (model, n, seed). Their fit generator is `SeedSequence([20261205, model_index, n, seed, 2000])`. The first half (the fit half, of size m = ⌊n/2⌋) fits the regressors. The second half (the held-out half) gives the scores. The conformal quantile of k scores at level q is the ⌈(k+1)q⌉-th smallest score, or +∞ when that exceeds k.

1. `base`: `hgb_qr_tuned` on all n, without correction. Its fit generator is the one e1 used, `[.., 1001]`, so its records must equal e1's. This checks that the harness is unchanged.
2. `split_only`: `hgb_qr_tuned` on the fit half, without correction. A control that separates the effect of halving the data from the effect of the correction.
3. `cqr_knn200` and `cqr_knn500`: per level q, the score is s_i = T_i − q̂_q(θ_i) on the held-out half.
   - At θ, the cutoff is q̂_q(θ) plus the conformal quantile at q of the scores of the k nearest held-out θ_i.
   - Distances are Euclidean after scaling each coordinate of θ by the width of its box.
4. `cqr_tree`: the same scores, localized by the leaves of a regression tree of T on θ.
   - The tree is fit on the fit half, with `min_samples_leaf = ⌈2·m^(2/3)⌉` (e1's partition rule), so it is honest with respect to the held-out half.
   - The cutoff is q̂_q(θ) plus the conformal quantile of the held-out scores in θ's leaf.
5. `cqr_norm_knn200` and `cqr_norm_knn500`: the normalized score is s = (T − q̂_0.5(θ)) / d(θ).
   - d(θ) = max(q̂_0.9(θ) − q̂_0.5(θ), δ), where δ = 0.01 × the median of q̂_0.9 − q̂_0.5 over the fit half.
   - Two HGB fits, at 0.5 and 0.9, on the fit half.
   - The cutoff at level q is q̂_0.5(θ) + d(θ) × the conformal quantile at q of the k nearest held-out scores.
6. M4 only, `round_base` and `round_best`: a discrete-aware round-up. The cutoff ĉ(θ) is replaced by the smallest support point of T at θ that is ≥ ĉ(θ).
   - Interpretation fixed now: the support of T moves with θ. It is taken as {λ(x_i; θ)} over the distinct observations x_i of the calibration set, evaluated at θ, which the user always can compute. The x_i are recovered by redrawing with the same generator; this is checked against the stored T.
   - `round_base` applies it to `base`.
   - `round_best` applies it to the best of candidates 3 to 5. "Best" is the lowest mean of the M2 and M3 worst-case deficits at n = 10k and level 0.90.

## Metrics

As in e1, per (model, candidate, n, level, seed):
- worst-case deficit over the grid, and over the interior (central 80% of the box);
- mean absolute coverage error and mean signed bias;
- fraction of grid points more than 0.02 under the nominal level;
- expected set size over the oracle set (M1, M2, M4);
- crossing rate;
- fit and predict time.

## Falsification test

A candidate fails if any of these holds:
- (a) at n = 10,000 and level 0.90, its mean over seeds of the worst-case deficit exceeds 0.03 on M2 or on M3;
- (b) its fit time exceeds 60 s at n = 50,000;
- (c) at n = 10,000 and level 0.90, its mean over seeds of the expected set size over the oracle's exceeds 1.15 on M1, M2 or M4. For M4 the round-up variants count in place of their parents when they are reported.

The hypothesis is supported if at least one of `cqr_knn500`, `cqr_tree` and `cqr_norm_knn500` passes. It is refuted if none of candidates 3 to 5 passes.

Compute budget: about 20 CPU-minutes.
