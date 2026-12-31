"""How often the test of local coverage rejects a method of exact coverage, and its power.

python validity.py valid|power <seeds>
"""

import itertools
import sys

import numpy as np

from fabulous.diagnostics._local import _count, _smallest_pvalue


def rejected(n, d, level, seeds, dip=None, end=False):
    # the fraction of seeds with p < 0.05 for θ uniform on the unit cube and coverage `level`,
    # or `dip` over a tenth of the range of the last parameter, at its end or at a random place
    count = 0
    for seed in range(seeds):
        rng = np.random.default_rng([seed, n, d])
        theta = rng.uniform(size=(n, d))
        start = 0.9 if end else rng.uniform(0, 0.9)
        inside = (theta[:, -1] >= start) & (theta[:, -1] < start + 0.1)
        coverage = level if dip is None else np.where(inside, dip, level)
        counts = _count(theta, rng.uniform(size=n) < coverage, level)
        count += _smallest_pvalue(counts, level) < 0.05
    return count / seeds


def valid(seeds):
    print(f"valid method, {seeds} seeds, standard error {np.sqrt(0.05 * 0.95 / seeds):.4f}")
    print("parameters, level, then rejections at 200, 1,000, 3,000 and 10,000 pairs")
    for d, level in itertools.product((1, 2, 5), (0.68, 0.95)):
        row = [rejected(n, d, level, seeds) for n in (200, 1_000, 3_000, 10_000)]
        print(d, level, row, flush=True)


def power(seeds):
    print(f"level 0.9, a dip on a tenth of the last parameter's range, {seeds} seeds")
    print("parameters, coverage in the dip, pairs, then power at a random place and at the end")
    for d, dip in itertools.product((1, 2, 5), (0.8, 0.7)):
        for n in (500, 1_000, 2_000, 5_000, 10_000):
            row = [rejected(n, d, 0.9, seeds, dip, end) for end in (False, True)]
            print(d, dip, n, row, flush=True)


if __name__ == "__main__":
    {"valid": valid, "power": power}[sys.argv[1]](int(sys.argv[2]))
