"""The coverage of the regressor tutorial's 90% sets near θ = 0.1 after each remedy.

`python remedies.py SEEDS` prints, for each seed and remedy, whether `fit` warns and the
coverage at each θ, counted on 2,000 simulations.
"""

import sys
import warnings

import numpy as np
from rates import decay, tutorial

import fabulous as fab
from fabulous.calibration.backends import boosting_quantile

THETA = np.array([0.1, 0.102, 0.105, 0.11, 0.12, 0.2, 1.0, 2.0, 2.9, 3.0])[:, None]


# the name, how many pairs are added, up to which θ, and the learner
REMEDIES = (
    ("network", 0, 0.1, None),
    ("network, 2,000 more pairs below 0.13", 2_000, 0.13, None),
    ("network, 10,000 more pairs below 0.15", 10_000, 0.15, None),
    ("network, 60,000 more pairs over the range", 60_000, 3, None),
    ("trees", 0, 0.1, boosting_quantile()),
    ("trees, 2,000 more pairs below 0.13", 2_000, 0.13, boosting_quantile()),
)


def main(seeds):
    warnings.simplefilter("ignore", fab.FabulousWarning)
    print("coverage at", *(f"{value:5g}" for value in THETA[:, 0]))
    for seed in range(seeds):
        statistic, theta, x, rng = tutorial(20_000, seed)
        repeated = np.repeat(THETA, 2_000, axis=0)
        t = statistic.paired(repeated, decay(repeated, rng)).reshape(len(THETA), -1)
        for name, extra, high, estimator in REMEDIES:
            added = rng.uniform(0.1, high, (extra, 1))
            calibrator = fab.Calibrator(statistic, levels=0.9, estimator=estimator, random_state=1)
            calibrator.fit(np.vstack([theta, added]), np.vstack([x, decay(added, rng)]))
            warned = calibrator._misfit.excess.any()
            coverage = (t <= calibrator.critical_values(THETA)[:, None]).mean(axis=1)
            print(f"{seed} {name:42} {'warns' if warned else 'silent':6}", coverage.round(2))


if __name__ == "__main__":
    main(int(sys.argv[1]))
