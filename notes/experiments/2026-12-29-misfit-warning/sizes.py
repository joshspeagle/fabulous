"""The share of fits that warn, by the size of the neighborhoods.

`python sizes.py CASE N SEEDS` fits `"quantile"` at level 0.9 once for each seed and repeats
the check with each size, with 100 pairs together with a second size, and with 100 pairs at a
limit of 1% of false warnings in place of 5%, for five simulations of exact cutoffs each.
"""

import sys
import warnings

import numpy as np
from rates import fit

import fabulous as fab
from fabulous.calibration import _misfit

SIZES = (50, 100, 200, 500)
JOINT = (200, 500)
REPEATS = 5


def main(case, n, seeds):
    warnings.simplefilter("ignore", fab.FabulousWarning)
    check, seen = _misfit.Misfit.from_pairs, {}

    def kept(*pairs):
        seen["pairs"] = pairs[:3]
        return check(*pairs)

    _misfit.Misfit.from_pairs = kept
    _misfit._MOST_NEIGHBORS = max(SIZES)
    choices = [(size, size, 0.05) for size in SIZES] + [(100, size, 0.05) for size in JOINT]
    warned = dict.fromkeys([*choices, (100, 100, 0.01)], 0)
    for seed in range(seeds):
        fit(case, "quantile", n, seed)
        for smaller, larger, limit in warned:
            _misfit._NEIGHBORS, _misfit._SHARE = smaller, larger / n
            _misfit._FALSE_ALARM = limit
            for repeat in range(REPEATS):
                rng = np.random.default_rng([seed, repeat])
                misfit = check(*seen["pairs"], rng)
                warned[smaller, larger, limit] += misfit.excess.any()
    for (smaller, larger, limit), count in warned.items():
        name = f"{smaller}" if smaller == larger else f"{smaller} and {larger}"
        share = count / (REPEATS * seeds)
        print(f"{case}, {n} pairs, neighborhoods of {name}, limit {limit:.0%}: {share:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
