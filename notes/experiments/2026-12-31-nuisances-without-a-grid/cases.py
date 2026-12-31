"""The test cases of the experiment, with the exact law of the statistic at each (θ, ν).

In the Gaussian cases x = θ + σ(θ, ν) ε with ε ~ N(0, 1), θ uniform on [−5, 5] and ν uniform on
[−1, 1]^q. The statistic (x − θ)² ignores ν, so P(Λ ≤ c ∣ θ, ν) = F(c/σ²) with F the χ² law with
one degree of freedom, and the critical value at level 1 − α is F⁻¹(1 − α) σ². `OnOff` is the
package's counting experiment with the likelihood ratio at a fixed background. The exact laws
serve only to measure. No method reads them.
"""

import functools
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, stats

import fabulous as fab

Floats = NDArray[np.float64]
LEVEL, PAIRS = 0.9, 10_000
INSIDE_WIDTH, TWO_WIDTH = 0.5, 0.4


def _centers(theta: Floats, q: int) -> Floats:
    # a point of the middle half of the box that moves with θ, (N, q)
    return 0.5 * np.sin(0.4 * theta[:, None] + 2.0 * np.arange(q))


def _bump(nu: Floats, center: Floats, width: float) -> Floats:
    return np.exp(-0.5 * np.sum(((nu - center) / width) ** 2, axis=-1))


def scale(shape: str, theta: Floats, nu: Floats) -> Floats:
    """σ(θ, ν) at θ (N,) and ν (N, q), shape (N,)."""
    q = nu.shape[1]
    if shape == "flat":
        return np.full(len(theta), 1.5)
    if shape == "inside":
        return 1 + 0.5 * _bump(nu, _centers(theta, q), INSIDE_WIDTH)
    if shape == "edge":
        # increasing in the first nuisance, with an interior maximum in the others
        rise = (1 + nu[:, 0]) / 2
        return 1 + 0.5 * rise * _bump(nu[:, 1:], _centers(theta, q)[:, 1:], INSIDE_WIDTH)
    # two maxima in opposite corners' quarters, whose order changes along θ
    offset = 0.55 + 0.1 * _centers(theta, q)
    heights = 0.5 + 0.05 * np.array([[1.0], [-1.0]]) * np.sin(0.8 * theta)
    return (
        1 + heights[0] * _bump(nu, offset, TWO_WIDTH) + heights[1] * _bump(nu, -offset, TWO_WIDTH)
    )


@dataclass(frozen=True)
class Gaussian:
    """One Gaussian case with q nuisances; ``margin`` widens the calibration's range of ν."""

    shape: str
    q: int
    margin: float = 0.0

    @property
    def name(self) -> str:
        return f"{self.shape}-{self.q}" + ("-wider" if self.margin else "")

    @property
    def box(self) -> Floats:
        return np.tile([-1.0, 1.0], (self.q, 1))

    def thetas(self) -> Floats:
        return np.linspace(-4.5, 4.5, 21)

    def fit(self, method: str, seed: int) -> fab.Calibrator:
        """A calibrator on (θ, ν), every column of interest, from 10,000 pairs."""
        shapes = ["flat", "inside", "edge", "two"]
        rng = np.random.default_rng([110, shapes.index(self.shape), self.q, seed])
        reach = 1 + 2 * self.margin
        theta = rng.uniform(-5, 5, PAIRS)
        nu = reach * rng.uniform(-1, 1, (PAIRS, self.q))
        t = (scale(self.shape, theta, nu) * rng.standard_normal(PAIRS)) ** 2
        calibrator = fab.Calibrator(method=method, levels=LEVEL, random_state=rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)
            return calibrator.fit_statistics(np.column_stack([theta, nu]), t)

    def least_favorable(self, theta: Floats) -> tuple[Floats, Floats]:
        """The ν of the largest exact critical value at each θ (N, q), and σ there (N,)."""
        nu, sigma = np.empty((len(theta), self.q)), np.empty(len(theta))
        starts = [np.zeros(self.q), np.full(self.q, 0.5), np.full(self.q, -0.5)]
        for i, value in enumerate(theta):
            found = [
                optimize.minimize(
                    lambda v, at=value: -scale(self.shape, np.array([at]), v[None])[0],
                    start,
                    bounds=self.box,
                    options={"ftol": 1e-14, "gtol": 1e-9},
                )
                for start in starts
            ]
            best = min(found, key=lambda result: result.fun)
            nu[i], sigma[i] = best.x, -best.fun
        return nu, sigma

    def coverage(self, theta: Floats, cutoffs: Floats) -> Floats:
        """Exact coverage at the least favorable ν of the sets with these cutoffs (N,)."""
        return stats.chi2(1).cdf(cutoffs / self.least_favorable(theta)[1] ** 2)

    def exact(self, theta: Floats) -> Floats:
        """The largest exact critical value over ν at each θ, shape (N,)."""
        return stats.chi2(1).ppf(LEVEL) * self.least_favorable(theta)[1] ** 2


@functools.cache
def _onoff_law(theta: tuple[float, ...]) -> Any:
    # the law at each θ beside 41 values of ν, which every coverage of `onoff` reads
    model = fab.examples.OnOff()
    nu = np.linspace(*model.nuisance_range, 41)
    rows = np.column_stack([np.repeat(theta, 41), np.tile(nu, len(theta))])
    return model.law(rows, statistic="fixed_background")


@dataclass(frozen=True)
class Counts:
    """`OnOff` with the likelihood ratio at a fixed background, one nuisance."""

    q: int = 1
    name: str = "onoff-1"

    @property
    def model(self) -> fab.examples.OnOff:
        return fab.examples.OnOff()

    @property
    def box(self) -> Floats:
        return np.array([self.model.nuisance_range])

    def thetas(self) -> Floats:
        return np.linspace(0, 5, 21)

    def fit(self, method: str, seed: int) -> fab.Calibrator:
        """A calibrator with a nuisance grid of two points, which the searches replace."""
        rng = np.random.default_rng([110, 9, 1, seed])
        parameters = self.model.prior.sample(PAIRS, rng=rng)
        x = self.model.simulate(parameters, rng=rng)
        calibrator = fab.Calibrator(
            self.model.statistic("fixed_background"),
            method=method,
            levels=LEVEL,
            nuisance_grid=self.box.T,
            random_state=rng,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)
            return calibrator.fit(parameters, x)

    def coverage(self, theta: Floats, cutoffs: Floats) -> Floats:
        """The least exact coverage over 41 values of ν of the sets with these cutoffs (N,)."""
        law = _onoff_law(tuple(theta))
        return law.cdf(np.repeat(cutoffs, 41)).reshape(-1, 41).min(axis=1)

    def exact(self, theta: Floats) -> Floats:
        """The largest exact critical value over 41 values of ν at each θ, shape (N,)."""
        return _onoff_law(tuple(theta)).ppf(LEVEL).reshape(-1, 41).max(axis=1)
