"""Round 2 control (fixed before it ran): is cqr_cv's lower worst deficit only its
higher mean coverage?

"quantile_matched": the package's "quantile" on all n pairs, refitted from the same
draws as its records in ../2026-12-06-cqr/run.jsonl, with its cutoffs at each level
raised or lowered by the one constant δ that makes its proposal-weighted mean coverage
equal to cqr_cv's on the same seed's pairs (run.jsonl). A conservative shift alone then
lowers the worst deficit by what this control's does; cqr_cv's further gain is shape.

Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-06-cqr"))

import numpy as np
import run as split
from scipy.optimize import brentq

from tests import exact_coverage as ec

HERE = Path(__file__).parent
TARGETS = {
    (r["example"], r["n"], r["seed"]): r["mean"]
    for r in map(json.loads, (HERE / "run.jsonl").read_text().splitlines())
    if r["variant"] == "cqr_cv"
}


def one(job):
    name, n, seed = job
    model, statistic_name, grid = ec.example(name)
    rng = np.random.default_rng([seed, n])
    theta = model.prior.sample(n, rng=rng)
    x = model.simulate(theta, rng=rng)
    t = model.evaluate(x, theta, statistic=statistic_name)
    values = split.cutoffs("quantile", theta, t, grid, rng)
    law = model.law(grid, statistic=statistic_name)
    weights = np.exp(model.prior.log_prob(grid))
    weights /= weights.sum()
    target = ec.LEVELS + np.array(TARGETS[name, n, seed])
    span = np.ptp(values) + 1.0
    shifts = [
        brentq(lambda d, j=j: weights @ law.cdf(values[:, j] + d) - target[j], -span, span)
        for j in range(len(ec.LEVELS))
    ]
    unshifted = ec.law_coverage(law, values)
    covered = ec.law_coverage(law, values + np.array(shifts))
    return {
        "example": name,
        "variant": "quantile_matched",
        "n": n,
        "seed": seed,
        "worst": (ec.LEVELS - covered).max(axis=0).tolist(),
        "mean": (weights @ covered - ec.LEVELS).tolist(),
        "worst_unshifted": (ec.LEVELS - unshifted).max(axis=0).tolist(),
        "shift": shifts,
    }


if __name__ == "__main__":
    jobs = [(name, n, seed) for n in ec.SIZES for name in ec.EXAMPLES[:3] for seed in ec.SEEDS]
    with Pool(4) as pool, (HERE / "control.jsonl").open("w") as f:
        for record in pool.imap_unordered(one, jobs):
            f.write(json.dumps(record) + "\n")
            f.flush()
