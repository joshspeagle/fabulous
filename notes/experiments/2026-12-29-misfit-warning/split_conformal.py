"""How many fits of the split conformal methods would warn on smooth laws, were they checked.

`python split_conformal.py N SEEDS` compares the pairs with the cutoffs at level 0.9.
"""

import sys
import warnings

import numpy as np

import fabulous as fab
from fabulous.calibration._misfit import Misfit
from tests.exact_coverage import example, simulate


def main(n, seeds):
    warnings.simplefilter("ignore", fab.FabulousWarning)
    level = np.array([0.9])
    for name in ("heteroscedastic", "gaussian"):
        for method in ("marginal_conformal", "partition"):
            warned = 0
            for seed in range(seeds):
                model, statistic, _ = example(name)
                theta, x, rng = simulate(model, n, seed)
                calibrator = fab.Calibrator(
                    model.statistic(statistic), method=method, levels=0.9, random_state=rng
                )
                beyond = ~calibrator.fit(theta, x).contains(theta, x, level)
                warned += Misfit.from_pairs(theta, beyond, level, rng).excess.any()
            print(f"{name}, {method}: {warned} of {seeds} fits")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
