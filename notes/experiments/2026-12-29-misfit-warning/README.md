# The misfit warning of `fit`

2026-12-29, issue #204, on the commit fe7f7a0 with the change of the issue. Python 3.13, NumPy
2.5, scikit-learn 1.10, PyTorch 2.16, one thread, one process on a shared machine of four cores.
The decisions that rest on it are in `notes/decisions/204.md`.

**How often `fit` warns** (`python rates.py CASE METHOD N FIRST LAST`, in `rates.jsonl`; `python
rates.py` prints this table). The cases are those of `tests/exact_coverage.py`, at level 0.9,
and `tutorial` is the regressor tutorial, whose `"quantile"` sets cover 0.00 at θ = 0.1. The
laws of `heteroscedastic`, `heteroscedastic_2d` and `gaussian` are smooth. The last column is
the exact coverage averaged over the range that a warning names, from the lowest to the highest
over the fits that warned. It is close to 0.9 where a warning is false. On `step`, the range can
hold θ on both sides of the step, where the coverage differs. For `"pvalue"` on
`heteroscedastic_2d` at 10,000 pairs, it is below 0.87 in 10 of the 15 fits that warned, whose
misses are real.

| Case | Method | Pairs | Fits | Warned | Coverage where it warned |
|---|---|---|---|---|---|
| tutorial | quantile | 20000 | 10 | 10 |  |
| scale | quantile | 10000 | 10 | 10 | 0.00 to 0.82 |
| tutorial | pvalue | 20000 | 10 | 3 |  |
| scale | pvalue | 10000 | 10 | 0 |  |
| step | quantile | 10000 | 100 | 20 | 0.80 to 0.91 |
| step | pvalue | 10000 | 50 | 8 | 0.81 to 0.90 |
| edge | quantile | 10000 | 20 | 0 |  |
| edge | pvalue | 10000 | 20 | 0 |  |
| heteroscedastic | quantile | 10000 | 200 | 3 | 0.90 to 0.91 |
| heteroscedastic_2d | quantile | 10000 | 200 | 1 | 0.90 to 0.90 |
| step | quantile | 50000 | 20 | 11 | 0.82 to 0.87 |
| heteroscedastic | pvalue | 10000 | 200 | 6 | 0.86 to 0.90 |
| heteroscedastic_2d | pvalue | 10000 | 200 | 15 | 0.84 to 0.90 |
| heteroscedastic | quantile | 50000 | 40 | 0 |  |
| heteroscedastic_2d | quantile | 50000 | 40 | 0 |  |
| tutorial | quantile_conformal | 20000 | 10 | 10 |  |
| heteroscedastic | quantile_conformal | 10000 | 60 | 2 | 0.91 to 0.91 |
| heteroscedastic_2d | quantile_conformal | 10000 | 60 | 0 |  |
| gaussian | quantile | 10000 | 50 | 2 | 0.90 to 0.90 |
| nuisance | quantile | 10000 | 20 | 0 |  |
| nuisance | pvalue | 10000 | 20 | 0 |  |
| counting | quantile | 10000 | 50 | 0 |  |
| counting | pvalue | 10000 | 50 | 0 |  |
| heteroscedastic | pvalue | 50000 | 30 | 1 | 0.88 to 0.88 |
| heteroscedastic_2d | pvalue | 50000 | 30 | 8 | 0.86 to 0.90 |

**The size of the neighborhoods** (`python sizes.py step 10000 50`, `python sizes.py tutorial
20000 10`, `python sizes.py step 50000 40` and `python sizes.py tutorial 50000 10`, in
`sizes.out`). The share of fits that warn, over five simulations of exact cutoffs for each fit,
also at a limit of 1% in place of 5%. At 100,000 pairs of one parameter, the limit on the tail
probability is 1.3e-5 in one simulation. Where 100 neighboring pairs hold 50 beyond the cutoff
of level 0.9, in place of 10, the probability is 6e-24 for these pairs and P(Binomial(1000, 0.1)
≥ 140) = 4e-5 for the nearest 1,000.

**The cutoffs of `"quantile_conformal"`** (`python conformal.py scale 10000 10`, then `step` and
`heteroscedastic` with 20 seeds, in `conformal.out`). A pair counts where the calibrator's own
set misses its θ, or where it exceeds the prediction of the fold that left it out, shifted by
the rank of the out-of-fold scores. On `scale` the second comparison warned in ten fits, in
seven of them where the sets cover with probability 1.00.

**The split conformal methods** (`python split_conformal.py 10000 20`, in
`split_conformal.out`). Were they checked, `"marginal_conformal"` would warn in every fit on two
smooth laws and `"partition"` in 4 of 40.

**The cost** (the time in `check_pairs` during `fit_statistics` with the default learners, at
levels 0.68, 0.9 and 0.95 on `heteroscedastic`, one run each). For `"quantile"`, `"pvalue"` and
`"quantile_conformal"` the check takes 0.21 of 12 s, 0.21 of 3.0 s and 0.86 of 51 s at 10,000
pairs, and 3.7 of 48 s, 3.9 of 25 s and 9.4 of 164 s at 100,000.

**What removes the tutorial's miss** (`python remedies.py 5`, in `remedies.out`). More pairs
with the default network leave the coverage at 0.00 at θ = 0.1, and the warning remains. Trees
without more pairs give no warning and cover 0.00 there in two of the five seeds. Trees with
2,000 more pairs below θ = 0.13 cover 0.80 to 0.94.

**With normal scores as the target (#202).** The same runs of `"quantile"` and
`"quantile_conformal"` after `"quantile"` changed its target (`notes/decisions/202.md`), in
`rates_normal_scores.jsonl`, which `rates.py` prints in place of `rates.jsonl`. The runs on
`heteroscedastic` at 10,000 pairs are 400: after the first 200 seeds gave 10 warnings, the limit
of 5%, the seeds 200 to 399 were added, and gave 5.

| Case | Method | Pairs | Fits | Warned | Coverage where it warned | Warned before, of fits |
|---|---|---|---|---|---|---|
| tutorial | quantile | 20000 | 10 | 10 |  | 10 of 10 |
| scale | quantile | 10000 | 10 | 0 |  | 10 of 10 |
| step | quantile | 10000 | 100 | 28 | 0.79 to 0.91 | 20 of 100 |
| step | quantile | 50000 | 20 | 16 | 0.78 to 0.87 | 11 of 20 |
| edge | quantile | 10000 | 20 | 0 |  | 0 of 20 |
| heteroscedastic | quantile | 10000 | 400 | 15 | 0.88 to 0.91 | 3 of 200 |
| heteroscedastic_2d | quantile | 10000 | 200 | 3 | 0.88 to 0.90 | 1 of 200 |
| gaussian | quantile | 10000 | 50 | 2 | 0.90 to 0.90 | 2 of 50 |
| nuisance | quantile | 10000 | 20 | 0 |  | 0 of 20 |
| counting | quantile | 10000 | 50 | 0 |  | 0 of 50 |
| heteroscedastic | quantile | 50000 | 40 | 2 | 0.89 to 0.90 | 0 of 40 |
| heteroscedastic_2d | quantile | 50000 | 40 | 0 |  | 0 of 40 |
| tutorial | quantile_conformal | 20000 | 10 | 10 |  | 10 of 10 |
| heteroscedastic | quantile_conformal | 10000 | 60 | 2 | 0.89 to 0.91 | 2 of 60 |
| heteroscedastic_2d | quantile_conformal | 10000 | 60 | 1 | 0.89 to 0.89 | 0 of 60 |

On `scale` the sets now cover, so the warning has nothing to find. In 40 fits on `step`, 12 of
them with a warning, the exact coverage at θ = 0.005 averages 0.79 in both groups, and is below
0.85 in every fit.
