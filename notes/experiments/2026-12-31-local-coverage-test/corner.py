"""Power for a dip in a corner of θ, without and with the cells of all parameters together.

python corner.py <seeds>
"""

import itertools
import sys

import numpy as np
from cells import CHOSEN, NOMINAL, dips, halvings, pvalue, scales


def families(theta, level):
    # the cells of each parameter alone, and with those of all of them in turn, each set
    # halved as often as the correction for its own number of cells allows
    n, d = theta.shape
    for together in (False, True):
        chosen = [[j] for j in range(d)] + ([list(range(d))] if together else [])
        count = len(chosen)
        k = scales(n, level, CHOSEN, lambda k, count=count: 1 + count * (2 ** (k + 1) - 2))
        yield [np.zeros(n, dtype=np.int64)] + [
            cell for columns in chosen for cell in halvings(theta, columns, k)
        ]


def main(seeds):
    print(f"level 0.9, coverage 0.7 in a corner of all the parameters, {seeds} seeds")
    print("parameters, pairs, share of θ, power with each parameter alone and with both")
    for d, n, share in itertools.product((2, 5), (1_000, 2_000, 5_000), (0.02, 0.05, 0.1)):
        rejected = []
        for seed in range(seeds):
            rng = np.random.default_rng([seed, n, d])
            theta = rng.uniform(size=(n, d))
            covered = rng.uniform(size=n) < np.where(dips(d)["corner"](theta, share), 0.7, 0.9)
            rejected.append(
                [pvalue(cells, covered, 0.9) < NOMINAL for cells in families(theta, 0.9)]
            )
        print(d, n, share, np.mean(rejected, axis=0).round(2).tolist(), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
