"""How often `fabulous.coverage` flags θ for a method that covers, by the number of pairs.

Run with `python false_flags.py seeds pairs...`. The true coverage is constant, at or above the
nominal level, so every flagged θ is false. The bands use the least number of refits that
gives no warning, 39, whose bands are narrower than those of the default 100. The last
column has coverage 0.99 for θ < 0 and 0.5 for θ > 0 at level 0.9, and gives the share
flagged on each side.
"""

import sys
from multiprocessing import Pool

import numpy as np

import fabulous as fab

VALID = ((0.9, 0.9), (0.95, 0.9), (0.68, 0.68))  # (coverage, level)


def flagged(case):
    n, coverage, level, seed = case
    rng = np.random.default_rng([seed, n])
    theta = rng.uniform(-1, 1, size=(n, 1))
    truth = coverage if coverage is not None else np.where(theta[:, 0] < 0, 0.99, 0.5)
    covered = rng.uniform(size=n) < truth
    report = fab.coverage(
        covered, theta, grid=np.linspace(-1, 1, 41), level=level, n_boot=39, rng=seed
    )
    flags = report.upper < level
    if coverage is None:
        return flags[:20].mean(), flags[21:].mean()
    return (flags.mean(),)


if __name__ == "__main__":
    seeds, *sizes = map(int, sys.argv[1:])
    titles = [f"C = {coverage}, level {level}" for coverage, level in VALID]
    print("pairs", *titles, "step: valid, not", sep=" | ")
    with Pool(2) as pool:
        for n in sizes:
            shares = [
                np.mean(pool.map(flagged, [(n, *case, s) for s in range(seeds)], 5), axis=0)
                for case in (*VALID, (None, 0.9))
            ]
            columns = (" ".join(f"{value:.3f}" for value in share) for share in shares)
            print(n, *columns, sep=" | ", flush=True)
