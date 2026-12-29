"""The coverage of a region of highest density on a grid, by the mass of its last point.

Run with `python last_point.py`. A region takes grid points by decreasing density until they
hold its level, and θ is inside when its density is at least that of the last point. The
content of that set under the exact posterior is the coverage of the indicators, averaged over
random positions of the posterior on the grid. For each limit on the mass of the last point:
the largest error of that average, over the settings where at most 1% of the regions exceed the
limit. The second table is for two parameters of standard deviations 10 and s spacings: the
error, and the share of regions for which one value of the second parameter holds more than
half of the mass and more than the level.
"""

import numpy as np
from scipy import stats

LEVELS = np.array([0.5, 0.68, 0.9, 0.95, 0.99])
LIMITS = (0.02, 0.03, 0.05, 0.1)


def gaussian(p):
    return lambda z: -(z**2).sum(axis=-1) / 2, lambda log: stats.chi2(p).cdf(-2 * log)


def outside(log):  # the content of {density ≥ exp(log)} for a density exp(−distance)
    return 1 - np.exp(log)


LAWS = {
    "Gaussian, p = 1": (1, *gaussian(1)),
    "Gaussian, p = 2": (2, *gaussian(2)),
    "Gaussian, p = 3": (3, *gaussian(3)),
    "Laplace": (1, lambda z: -np.abs(z[..., 0]), outside),
    "exponential": (1, lambda z: np.where(z[..., 0] >= 0, -z[..., 0], -np.inf), outside),
}


def regions(log_density, content):
    # the content of each level's region and the mass of its last point
    order = np.argsort(-log_density)
    mass = np.exp(log_density[order] - log_density[order[0]])
    mass /= mass.sum()
    last = np.minimum(np.searchsorted(np.cumsum(mass), LEVELS), len(mass) - 1)
    return content(log_density[order[last]]), mass[last]


def mesh(*half):
    axes = np.meshgrid(*(np.arange(-h, h + 1.0) for h in half), indexing="ij")
    return np.stack(axes, axis=-1)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    worst = dict.fromkeys(LIMITS, (0.0, ""))
    for name, (p, log_density, content) in LAWS.items():
        for spacing in np.geomspace(0.1 if p < 3 else 0.5, 4, 14 if p < 3 else 9):
            points = mesh(*[int(np.ceil((12 if p == 1 else 6) / spacing)) + 1] * p).reshape(-1, p)
            offsets = rng.uniform(-0.5, 0.5, size=({1: 3000, 2: 600, 3: 150}[p], p))
            pairs = [regions(log_density((points + u) * spacing), content) for u in offsets]
            held, last = (np.array(values) for values in zip(*pairs, strict=True))
            errors = np.abs(held.mean(axis=0) - LEVELS)
            for limit in LIMITS:
                silent = (last > limit).mean(axis=0) <= 0.01
                for error, level in zip(errors[silent], LEVELS[silent], strict=True):
                    where = f"{name}, spacing {spacing:.2f}, level {level}"
                    worst[limit] = max(worst[limit], (round(float(error), 3), where))
    for limit, (error, where) in worst.items():
        print(f"limit {limit}: largest error {error} ({where})")

    log_density, content = gaussian(2)
    print("s", *LEVELS, sep=" | ")
    for s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        held, heaviest = [], []
        for u in rng.uniform(-0.5, 0.5, size=(500, 2)):
            values = log_density((mesh(60, 9) + u) / (10, s))
            held.append(regions(values.ravel(), content)[0])
            rows = np.exp(values - values.max()).sum(axis=0)
            heaviest.append(rows.max() / rows.sum())
        thin = np.array(heaviest)[:, None] > np.maximum(LEVELS, 0.5)
        columns = zip(np.mean(held, axis=0) - LEVELS, thin.mean(axis=0), strict=True)
        print(s, *(f"{error:+.3f} {share:.2f}" for error, share in columns), sep=" | ")
