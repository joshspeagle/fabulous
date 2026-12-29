"""The error of `fabulous.hpd_indicators` against the spacing of its grid.

Run with `python hpd_spacing.py`. The posterior is N(x, 1) on each axis and θ is drawn from
it, so a region at each level covers θ at that level. For each spacing, in posterior standard
deviations: the coverage of the indicators minus the level (its standard error is at most
0.0035), the share of indicators that differ from those of the exact region, and the share of
regions that the warning counts.
"""

import re
import warnings

import numpy as np
from scipy import stats

import fabulous as fab

LEVELS = (0.5, 0.68, 0.9, 0.95)


class Normal:
    def log_prob(self, theta, x):
        return stats.norm.logpdf(theta - x).sum(axis=1)


def errors(p, spacing, n=20_000):
    rng = np.random.default_rng([p, int(1000 * spacing)])
    x = rng.uniform(0, spacing, size=(n, p))
    theta = x + rng.normal(size=(n, p))
    reach = int(np.ceil(6 / spacing)) + 1
    grid = fab.Grid.regular([[-reach * spacing, reach * spacing]] * p, 2 * reach + 1)
    distance = ((theta - x) ** 2).sum(axis=1)
    for level in LEVELS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            inside = fab.hpd_indicators(Normal(), theta, x, grid, level)
        counts = [re.match(r"(\d+) of", str(w.message)) for w in caught]
        warned = sum(int(count[1]) for count in counts) / n
        wrong = inside != (distance <= stats.chi2(p).ppf(level))
        yield f"{inside.mean() - level:+.3f} {wrong.mean():.3f} {warned:.2f}"


if __name__ == "__main__":
    print("p | spacing", *(f"level {level}" for level in LEVELS), sep=" | ")
    for p, spacings in (
        (1, (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4)),
        (2, (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4)),
    ):
        for spacing in spacings:
            print(p, spacing, *errors(p, spacing), sep=" | ", flush=True)
