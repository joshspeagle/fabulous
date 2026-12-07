"""Conformalized quantile regression for the critical values (issue #107): its plain
and Mondrian forms against "quantile", "partition" and "conformal".

CQR (Romano, Patterson & Candès 2019) fits the quantile learner q̂_α(θ) on one half A
of the calibration pairs and computes the scores sᵢ = tᵢ − q̂_α(θᵢ) on the other half B.
- "cqr": ĉ_α(θ) = q̂_α(θ) + s_(k), the k-th smallest score, k = ⌈(|B| + 1)(1 − α)⌉, as
  "conformal" takes its cutoff, so the sets cover at least 1 − α marginally over the
  proposal.
- "mondrian_cqr": the shift per cell, by the package's "partition" fitted to (θ, s) on
  B, which grows its tree on half of B and takes each cell's conformal quantile of the
  scores on the other half.
- "quantile_half": q̂_α of half A alone, the uncorrected fit CQR starts from.
- "quantile", "partition" and "conformal": the package's methods on all n pairs.

Fixed before the run, not tuned: the default learners, halves of equal size, the
levels 0.68 / 0.90 / 0.95 and the seeding of tests/exact_coverage.py (θ and x from
np.random.default_rng([seed, n])); the split and the learners draw from the same
generator after the simulation. The four exact examples, n = 2,000, 10,000 and 50,000,
seeds 0 to 4.

Per fit: the worst deficit max_θ (level − C(θ)) and the proposal-weighted mean
coverage minus the level, at each level, from the exact law of the statistic; and the
fit's CPU seconds, one thread.

Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import fabulous as fab
from tests import exact_coverage as ec

HERE = Path(__file__).parent
VARIANTS = ("quantile", "partition", "conformal", "quantile_half", "cqr", "mondrian_cqr")


def cutoffs(variant, theta, t, grid, rng):
    # the critical values ĉ_α at the grid, (m, 3)
    if variant in ("quantile", "partition", "conformal"):
        levels = ec.LEVELS if variant == "quantile" else None
        calibrator = fab.Calibrator(method=variant, levels=levels)
        return calibrator.fit_statistics(theta, t, rng=rng).critical_values(grid, ec.LEVELS)
    order = rng.permutation(len(t))
    a, b = order[: len(t) // 2], order[len(t) // 2 :]
    quantile = fab.Calibrator(method="quantile", levels=ec.LEVELS)
    quantile.fit_statistics(theta[a], t[a], rng=rng)
    if variant == "quantile_half":
        return quantile.critical_values(grid, ec.LEVELS)
    fitted = quantile.critical_values(grid, ec.LEVELS)
    scores = t[b, None] - quantile.critical_values(theta[b], ec.LEVELS)  # (|B|, 3)
    if variant == "cqr":
        k = np.ceil((len(b) + 1) * ec.LEVELS).astype(int)  # finite: k ≤ |B| here
        shift = np.sort(scores, axis=0)[k - 1, np.arange(len(ec.LEVELS))]
        return fitted + shift
    shifts = [
        fab.Calibrator(method="partition", levels=[level])
        .fit_statistics(theta[b], scores[:, j], rng=rng)
        .critical_values(grid, level)
        for j, level in enumerate(ec.LEVELS)
    ]
    return fitted + np.column_stack(shifts)


def one(job):
    name, variant, n, seed = job
    model, statistic_name, grid = ec.example(name)
    rng = np.random.default_rng([seed, n])
    theta = model.prior.sample(n, rng=rng)
    x = model.simulate(theta, rng=rng)
    t = model.evaluate(x, theta, statistic=statistic_name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", fab.CalibrationWarning)
        start = time.process_time()
        values = cutoffs(variant, theta, t, grid, rng)
        seconds = time.process_time() - start
    covered = ec.law_coverage(model.law(grid, statistic=statistic_name), values)
    weights = np.exp(model.prior.log_prob(grid))
    weights /= weights.sum()
    return {
        "example": name,
        "variant": variant,
        "n": n,
        "seed": seed,
        "worst": (ec.LEVELS - covered).max(axis=0).tolist(),
        "mean": (weights @ covered - ec.LEVELS).tolist(),
        "seconds": seconds,
        "warnings": sorted({str(w.message)[:80].rsplit(" ", 1)[0] for w in caught}),
    }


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
        for record in pool.imap_unordered(one, jobs):
            f.write(json.dumps(record) + "\n")
            f.flush()
