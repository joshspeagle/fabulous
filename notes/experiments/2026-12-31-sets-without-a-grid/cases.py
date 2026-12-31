"""The problems of the experiment, with exact membership, volume and marginal intervals (#106)."""

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import interpolate, special, stats

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
LEVEL = 0.9


@dataclass
class Problem:
    """One observation: the truth, its exact set, and posterior draws."""

    theta: Floats  # (p,)
    member: Callable[[Floats], Bools]
    posterior: Floats  # (draws, p)
    volume: float
    interval: Floats  # (p, 2), NaN for an empty set


def _noncentral_quantile(p: int, largest: float) -> Callable[[Floats], Floats]:
    # c(nc), the LEVEL quantile of a noncentral χ² with p degrees of freedom, by a cubic
    # spline in √(1 + nc); `check.py` bounds its error
    root = np.linspace(1, math.sqrt(1 + largest), 2_001)
    return interpolate.CubicSpline(root, stats.ncx2.ppf(LEVEL, p, np.maximum(root**2 - 1, 1e-12)))


class Gaussian:
    """`GaussianMean(p, prior_scale)` with the Waldo statistic, seen in θ' = Aθ.

    The posterior is N(kx + shift √v, widen² v I) as `misspecified_posterior` gives it. The set
    is ‖c − θ‖² ≤ k² q(nc) with c the posterior's mean, nc = (1 − k)² ‖θ − e‖² / k² and
    e = shift √v / (1 − k). It is symmetric about the line through c and e, so its volume and its
    extent in any direction are one-dimensional integrals and maxima.
    """

    def __init__(
        self,
        p: int,
        *,
        prior_scale: float = 2.0,
        truth_scale: float = 2.0,
        shift: float = 0.0,
        widen: float = 1.0,
        correlated: bool = False,
    ):
        self.p, self.truth_scale, self.widen = p, truth_scale, widen
        self.k = prior_scale**2 / (prior_scale**2 + 1)
        self.sd = math.sqrt(self.k)
        self.offset = np.full(p, shift * self.sd)
        self.e = self.offset / (1 - self.k)
        self.quantile = _noncentral_quantile(p, 4_000.0)
        self.a = np.eye(p)
        if correlated:
            basis, _ = np.linalg.qr(np.random.default_rng(106).standard_normal((p, p)))
            self.a = basis * np.geomspace(0.2, 2.0, p)

    def _inside(self, distance2: Floats, from_e2: Floats) -> Bools:
        nc = (1 - self.k) ** 2 * from_e2 / self.k**2
        return distance2 <= self.k**2 * self.quantile(np.sqrt(1 + nc))

    def problem(self, rng: np.random.Generator, draws: int) -> Problem:
        truth = self.truth_scale * rng.standard_normal(self.p)
        x = truth + rng.standard_normal(self.p)
        c = self.k * x + self.offset
        noise = rng.standard_normal((draws, self.p))
        inverse = np.linalg.inv(self.a)

        def member(theta: Floats) -> Bools:
            base = theta @ inverse.T
            return self._inside(
                np.square(base - c).sum(axis=1), np.square(base - self.e).sum(axis=1)
            )

        volume, interval = self.exact(c)
        posterior = (c + self.widen * self.sd * noise) @ self.a.T
        return Problem(self.a @ truth, member, posterior, volume, interval)

    def exact(self, c: Floats) -> tuple[float, Floats]:
        axis = c - self.e
        distance = float(np.linalg.norm(axis))
        axis = axis / distance

        def on_axis(t: Floats) -> Bools:
            return self._inside((t - distance) ** 2, t**2)

        ends = []
        for sign in (-1.0, 1.0):  # θ = e + t·axis: from c, which is in the set, to each end
            low, high = distance, distance + sign * 60.0
            for _ in range(60):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if on_axis(np.array(middle)) else (low, middle)
            ends.append(low)
        if self.p == 1:
            points = np.sort(self.e[0] + np.array(ends) * axis[0]) * self.a[0, 0]
            return float(np.ptp(points)), points[None]
        nodes, weights = special.roots_legendre(200)
        angle = 0.5 * math.pi * nodes
        half = 0.5 * (ends[1] - ends[0])
        t = 0.5 * (ends[0] + ends[1]) + half * np.sin(angle)
        # the radius across the axis at each t, where the set is an interval of r² from 0
        low, high = np.zeros(len(t)), np.full(len(t), 60.0**2)
        for _ in range(60):
            middle = 0.5 * (low + high)
            inside = self._inside((t - distance) ** 2 + middle, t**2 + middle)
            low, high = np.where(inside, middle, low), np.where(inside, high, middle)
        r = np.sqrt(low)
        q = self.p - 1
        ball = math.exp(0.5 * q * math.log(math.pi) - math.lgamma(0.5 * q + 1))
        slices = ball * r**q * half * np.cos(angle) * 0.5 * math.pi
        volume = float(weights @ slices) * abs(float(np.linalg.det(self.a)))
        interval = np.empty((self.p, 2))
        fine = np.concatenate([[ends[0]], t, [ends[1]]])
        across = interpolate.PchipInterpolator(fine, np.concatenate([[0.0], r, [0.0]]))
        dense = np.linspace(ends[0], ends[1], 4_001)
        dense_r = across(dense)
        for j, direction in enumerate(self.a):  # θ'_j = direction · θ
            slope = direction @ axis
            rest = math.sqrt(max(direction @ direction - slope**2, 0.0))
            base = direction @ self.e
            interval[j] = (
                base + np.min(slope * dense - rest * dense_r),
                base + np.max(slope * dense + rest * dense_r),
            )
        return volume, interval


class Ring:
    """x ~ N(‖θ‖, 1) in two dimensions: the set |x − ‖θ‖| ≤ z is a ring, a disc or empty.

    ‖θ‖ is uniform on [0, 6]. The posterior is under θ ~ N(0, 3² I).
    """

    p = 2
    cutoff = math.sqrt(stats.chi2.ppf(LEVEL, 1))

    def problem(self, rng: np.random.Generator, draws: int) -> Problem:
        angle, radius = rng.uniform(0, 2 * math.pi), rng.uniform(0, 6)
        theta = radius * np.array([math.cos(angle), math.sin(angle)])
        x = radius + rng.standard_normal()
        grid = np.linspace(0, 20, 20_001)
        log = np.log(np.maximum(grid, 1e-300)) - 0.5 * (x - grid) ** 2 - grid**2 / 18
        cdf = np.cumsum(np.exp(log - log.max()))
        r = np.interp(rng.random(draws), cdf / cdf[-1], grid)
        a = rng.uniform(0, 2 * math.pi, draws)
        posterior = np.column_stack([r * np.cos(a), r * np.sin(a)])

        def member(point: Floats) -> Bools:
            return np.abs(x - np.linalg.norm(point, axis=1)) <= self.cutoff

        low, high = max(0.0, x - self.cutoff), x + self.cutoff
        if high < 0:
            return Problem(theta, member, posterior, 0.0, np.full((2, 2), np.nan))
        return Problem(
            theta, member, posterior, math.pi * (high**2 - low**2), np.tile([-high, high], (2, 1))
        )


class Pieces:
    """x ~ N((|θ₁|, θ₂), I): the set is two discs around (±x₁, x₂), cut at θ₁ = 0.

    |θ₁| is uniform on [3, 6] and θ₂ standard normal. The posterior under a flat prior has two
    equal modes. With ``hidden`` its draws miss the mode at θ₁ < 0, as a poor network's might,
    and |θ₁| is uniform on [3, 15], so that the two discs may be far apart.
    """

    p = 2
    radius = math.sqrt(stats.chi2.ppf(LEVEL, 2))

    def __init__(self, hidden: bool):
        self.hidden = hidden

    def problem(self, rng: np.random.Generator, draws: int) -> Problem:
        sign = rng.choice([-1.0, 1.0])
        theta = np.array([sign * rng.uniform(3, 15 if self.hidden else 6), rng.standard_normal()])
        x = np.array([abs(theta[0]), theta[1]]) + rng.standard_normal(2)
        posterior = np.empty((0, 2))
        while len(posterior) < draws:
            batch = x + rng.standard_normal((2 * draws, 2))
            posterior = np.concatenate([posterior, batch[batch[:, 0] > 0]])
        posterior = posterior[:draws]
        if not self.hidden:
            posterior[:, 0] *= rng.choice([-1.0, 1.0], draws)

        def member(point: Floats) -> Bools:
            return (np.abs(point[:, 0]) - x[0]) ** 2 + (point[:, 1] - x[1]) ** 2 <= self.radius**2

        # each disc loses its segment beyond θ₁ = 0
        r, d = self.radius, float(np.clip(x[0], -self.radius, self.radius))
        area = math.pi * r**2 - (r**2 * math.acos(d / r) - d * math.sqrt(r**2 - d**2))
        reach = x[0] + r
        half = r if x[0] >= 0 else math.sqrt(max(r**2 - x[0] ** 2, 0.0))
        interval = np.array([[-reach, reach], [x[1] - half, x[1] + half]])
        if reach < 0:
            return Problem(theta, member, posterior, 0.0, np.full((2, 2), np.nan))
        return Problem(theta, member, posterior, 2 * area, interval)


CASES: dict[str, Callable[[], Gaussian | Ring | Pieces]] = {
    **{f"matched-{p}": functools.partial(Gaussian, p) for p in (1, 2, 3, 4, 5, 10)},
    "correlated-5": functools.partial(Gaussian, 5, correlated=True),
    "wrong-5": functools.partial(Gaussian, 5, shift=1.0, widen=0.5),
    "strong-prior-5": functools.partial(Gaussian, 5, prior_scale=1.0),
    "ring": Ring,
    "pieces": functools.partial(Pieces, hidden=False),
    "hidden-piece": functools.partial(Pieces, hidden=True),
}
