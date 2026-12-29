"""Statistics that are infinite with a probability q(θ), and the exact coverage of cutoffs."""

import numpy as np
from scipy import stats

LEVELS = np.array([0.68, 0.9, 0.95])
GRID = np.linspace(-1, 1, 200)[:, None]
N = 10_000


def _constant(q):
    return lambda theta: np.full(len(theta), q)


SHARES = {f"{q}": _constant(q) for q in (0.05, 0.09, 0.12, 0.2, 0.3)} | {
    # an infinite share on θ > 0 alone, and shares that pass through every α continuously
    "0.12 at θ > 0": lambda theta: 0.12 * (theta > 0),
    "0.3 at θ > 0": lambda theta: 0.3 * (theta > 0),
    "ramp": lambda theta: 0.2 * (theta + 1),
    "bump": lambda theta: 0.5 * np.exp(-0.5 * (theta / 0.15) ** 2),
}
# the finite values are z², with z standard normal, standard Cauchy, normal of scale 10^θ, or
# 0, 1 or 2 with the probabilities ATOMS, so that the largest value has one above most α
LAWS = ("normal", "cauchy", "scale", "atoms")
ATOMS = np.array([0.42, 0.32, 0.26])


def _draws(law, rng):
    if law == "atoms":
        return rng.choice(3, N, p=ATOMS).astype(float)
    return rng.standard_cauchy(N) if law == "cauchy" else rng.standard_normal(N)


def _within(law, z):
    # P(|Z| ≤ z); a z within 0.01 below an atom counts as at the atom, which a discrete
    # statistic's projection does
    if law == "atoms":
        return np.cumsum(ATOMS)[np.floor(z + 0.01).clip(0, 2).astype(int)]
    return 2 * (stats.cauchy if law == "cauchy" else stats.norm).cdf(z) - 1


def draw(law, share, seed):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-1, 1, N)
    t = _draws(law, rng) ** 2 * (10 ** (2 * theta) if law == "scale" else 1)
    t[rng.random(N) < SHARES[share](theta)] = np.inf
    return theta[:, None], t


def summary(law, share, cutoffs):
    # for cutoffs (m, k) on GRID: the worst deficit of the coverage, and the share of the θ at
    # which the cutoff is infinite although q(θ) ≤ α, or finite although q(θ) > α
    q = SHARES[share](GRID[:, 0])[:, None]
    infinite = np.isinf(cutoffs)
    scale = 10 ** (2 * GRID) if law == "scale" else 1
    z = np.sqrt(np.where(infinite, 0, cutoffs).clip(0) / scale)
    covered = np.where(infinite, 1, (1 - q) * _within(law, z))
    return {
        "worst_deficit": (LEVELS - covered).max(axis=0).round(4).tolist(),
        "misread": (infinite != (q > 1 - LEVELS + 1e-12)).mean(axis=0).round(4).tolist(),
    }
