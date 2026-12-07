"""Cross-fitted conformalized quantile regression (Q-23, DECISIONS #66, issue #107).

Split CQR (../2026-12-06-cqr/) fits the quantile learner on half the pairs, so its
local shape comes from half the data. The variants here fit it on all of them:

- "cqr_swap": split CQR twice, with the halves swapped, and the two shifted cutoffs
  averaged, as ../2026-12-06-cqr/README.md proposed.
- "cqr_cv": CV+ (Barber, Candès, Ramdas & Tibshirani, arXiv:1905.02928v3, Eq. 11) on
  the one-sided score. With K folds, q̂₋ₖ is fitted without fold k,
  sᵢ = tᵢ − q̂₋ₖ₍ᵢ₎(θᵢ), and ĉ_α(θ) is the ⌈(1 − α)(n + 1)⌉-th smallest of
  q̂₋ₖ₍ᵢ₎(θ) + sᵢ over the n pairs.
- "quantile_bag" (round 2, a control): the mean of the K fits q̂₋ₖ(θ) of "cqr_cv",
  the same fits from the same draws, with no conformal shift.
- "cqr_full": q̂ fitted on all n pairs, shifted by the ⌈(1 − α)(n + 1)⌉-th smallest of
  the same out-of-fold scores sᵢ; it has no finite-sample guarantee.

Fixed before the run, not tuned: K = 5 folds, the default learner of "quantile", the
levels, examples, sizes and seeds of tests/exact_coverage.py, and its seeding of θ and
x (np.random.default_rng([seed, n])), as in ../2026-12-06-cqr/run.py, whose records of
"quantile" and "cqr" share each seed's pairs with these.

Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-06-cqr"))

import numpy as np
import run as split

import fabulous as fab
from tests import exact_coverage as ec

HERE = Path(__file__).parent
VARIANTS = ("cqr_swap", "cqr_cv", "cqr_full", "quantile_bag")
FOLDS = 5


def quantile(theta, t, rng):
    return fab.Calibrator(method="quantile", levels=ec.LEVELS).fit_statistics(theta, t, rng=rng)


def cutoffs(variant, theta, t, grid, rng):
    # the critical values ĉ_α at the grid, (m, 3)
    n, levels = len(t), np.arange(len(ec.LEVELS))
    order = rng.permutation(n)
    rank = np.ceil((n + 1) * ec.LEVELS).astype(int)  # ≤ n for these n and levels
    if variant == "cqr_swap":
        halves = order[: n // 2], order[n // 2 :]
        shifted = []
        for a, b in (halves, halves[::-1]):
            fitted = quantile(theta[a], t[a], rng)
            scores = t[b, None] - fitted.critical_values(theta[b], ec.LEVELS)
            k = np.ceil((len(b) + 1) * ec.LEVELS).astype(int)
            shift = np.sort(scores, axis=0)[k - 1, levels]
            shifted.append(fitted.critical_values(grid, ec.LEVELS) + shift)
        return (shifted[0] + shifted[1]) / 2
    folds = np.array_split(order, FOLDS)
    scores = np.empty((n, len(ec.LEVELS)))
    at_grid = []
    for fold in folds:
        rest = np.setdiff1d(order, fold)
        fitted = quantile(theta[rest], t[rest], rng)
        scores[fold] = t[fold, None] - fitted.critical_values(theta[fold], ec.LEVELS)
        at_grid.append(fitted.critical_values(grid, ec.LEVELS))
    if variant == "quantile_bag":
        return np.mean(at_grid, axis=0)
    if variant == "cqr_full":
        shift = np.sort(scores, axis=0)[rank - 1, levels]
        return quantile(theta, t, rng).critical_values(grid, ec.LEVELS) + shift
    out = np.empty((len(grid), len(ec.LEVELS)))
    for j in levels:
        for rows in np.array_split(np.arange(len(grid)), max(1, len(grid) * n // 2_000_000)):
            # q̂₋ₖ₍ᵢ₎(θ) + sᵢ for each grid θ (rows) and pair i (columns)
            values = np.concatenate(
                [
                    g[rows, j, None] + scores[fold, j]
                    for g, fold in zip(at_grid, folds, strict=True)
                ],
                axis=1,
            )
            out[rows, j] = np.partition(values, rank[j] - 1, axis=1)[:, rank[j] - 1]
    return out


# at import, so that worker processes get it under any start method
split.VARIANTS, split.cutoffs = VARIANTS, cutoffs

if __name__ == "__main__":
    out = HERE / "run.jsonl"
    jobs = [
        (name, variant, n, seed)
        for n in ec.SIZES
        for name in ec.EXAMPLES
        for variant in VARIANTS
        for seed in ec.SEEDS
    ]
    done = set()
    if out.exists():
        done = {
            tuple(json.loads(line)[k] for k in ("example", "variant", "n", "seed"))
            for line in out.read_text().splitlines()
        }
    jobs = [j for j in jobs if j not in done]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool, out.open("a") as f:
        for record in pool.imap_unordered(split.one, jobs):
            f.write(json.dumps(record) + "\n")
            f.flush()
