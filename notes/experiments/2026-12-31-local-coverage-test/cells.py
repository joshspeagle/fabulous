"""Power of the test of local coverage with several sets of cells and smallest cells.

python cells.py <parameters> <seeds>
"""

import itertools
import sys

import numpy as np
from scipy import stats

from fabulous.diagnostics._local import _halved

NOMINAL = 0.05
# the miss rate, in units of nominal, that the smallest cell finds, and with what probability
RULES = {"2x, 0.8": (2, 0.8), "2x, 0.5": (2, 0.5), "3x, 0.8": (3, 0.8), "3x, 0.5": (3, 0.5)}
CHOSEN = "3x, 0.5"
WIDTHS = (0.02, 0.05, 0.1, 0.2, 0.5)


def scales(n, level, rule, cells):
    # how often to halve n pairs, when halving k times makes cells(k) cells to correct for
    misses, power = RULES[rule]
    coverage, k = max(1 - misses * (1 - level), 0), 0
    while True:
        size = n >> (k + 1)
        rejected = stats.binom.ppf(NOMINAL / cells(k + 1), size, level) - 1
        if not stats.binom.cdf(rejected, size, coverage) >= power:
            return k
        k += 1


def halvings(theta, columns, k):
    # the cells of each scale from the first, at medians of the columns in turn
    cell, found = np.zeros(len(theta), dtype=np.int64), []
    for scale in range(k):
        cell = _halved(cell, theta[:, columns[scale % len(columns)]])
        found.append(cell)
    return found


def quantile_grid(theta, bins=10):
    # one partition into at most `bins` cells, as the binned estimate of a report
    per_axis = int(bins ** (1 / theta.shape[1]) + 1e-9)
    cell = np.zeros(len(theta), dtype=np.int64)
    for column in theta.T:
        edges = np.quantile(column, np.arange(1, per_axis) / per_axis)
        cell = cell * per_axis + np.searchsorted(edges, column, side="right")
    return [cell]


def candidates(theta, level):
    # the sets of cells compared: partitions to be tested together, by name
    n, d = theta.shape
    whole, together = [np.zeros(n, dtype=np.int64)], list(range(d))
    families = d + (d > 1)

    def all_scales(rule):
        k = scales(n, level, rule, lambda k: 1 + families * (2 ** (k + 1) - 2))
        alone = [cell for j in range(d) for cell in halvings(theta, [j], k)]
        return whole + alone + (halvings(theta, together, k) if d > 1 else [])

    k = scales(n, level, CHOSEN, lambda k: 2**k)
    one = (whole + halvings(theta, together, k))[-1:]
    k = scales(n, level, CHOSEN, lambda k: 2 ** (k + 1) - 1)
    found = {"10 bins": quantile_grid(theta), "one scale": one}
    found["together"] = whole + halvings(theta, together, k)
    return found | {rule: all_scales(rule) for rule in RULES}


def pvalue(cells, covered, level):
    smallest, count = 1.0, 0
    for cell in cells:
        size = np.bincount(cell)
        hits = np.bincount(cell[covered], minlength=len(size))
        smallest = min(smallest, stats.binom.cdf(hits, size, level)[size > 0].min())
        count += np.count_nonzero(size)
    return count * smallest


def dips(d):
    # where coverage is low, for θ uniform on the unit cube, by name and share of θ
    shapes = {
        "end of the first": lambda theta, w: theta[:, 0] < w,
        "middle of the first": lambda theta, w: abs(theta[:, 0] - 0.5) < w / 2,
    }
    if d > 1:
        shapes |= {
            "end of the last": lambda theta, w: theta[:, -1] < w,
            "corner": lambda theta, w: (theta < w ** (1 / d)).all(axis=1),
            "center": lambda theta, w: (abs(theta - 0.5) < w ** (1 / d) / 2).all(axis=1),
        }
    return shapes


def main(d, seeds):
    for level, n in itertools.product((0.68, 0.95), (500, 2_000, 10_000)):
        rejected = {}
        for seed in range(seeds):
            rng = np.random.default_rng([seed, n, d])
            theta, uniform = rng.uniform(size=(n, d)), rng.uniform(size=n)
            cells = candidates(theta, level)
            for (shape, inside), width, misses in itertools.product(
                dips(d).items(), WIDTHS, (2, 3)
            ):
                low = max(1 - misses * (1 - level), 0)
                covered = uniform < np.where(inside(theta, width), low, level)
                row = [pvalue(each, covered, level) < NOMINAL for each in cells.values()]
                rejected.setdefault((shape, width, misses), []).append(row)
        power = {dip: np.mean(rows, axis=0) for dip, rows in rejected.items()}
        # the dips that some candidate finds and not every one always does
        power = {dip: x for dip, x in power.items() if x.max() > 0.15 and x.min() < 0.9}
        print(f"\n{d} parameters, level {level}, {n} pairs, {len(power)} dips")
        print(f"{'':28s}" + "".join(f"{name:>11s}" for name in cells))
        if not power:
            continue
        table = np.array(list(power.values()))
        print(f"{'mean power':28s}" + "".join(f"{x:11.2f}" for x in table.mean(axis=0)))
        worst = (table.max(axis=1, keepdims=True) - table).max(axis=0)
        print(f"{'most below the best':28s}" + "".join(f"{x:11.2f}" for x in worst))
        for shape in dips(d):
            rows = [each for dip, each in power.items() if dip[0] == shape]
            if rows:
                print(f"{shape:28s}" + "".join(f"{x:11.2f}" for x in np.mean(rows, axis=0)))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
