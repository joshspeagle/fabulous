from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy import special, stats

from fabulous._arrays import FloatArray, as_levels


class _Law(ABC):
    # quantiles at one level or several, from a law's quantile at one level at each of n θ
    def ppf(self, level: Any) -> FloatArray:
        levels = as_levels("level", level)
        quantiles = np.column_stack([self._ppf(q) for q in np.atleast_1d(levels)])
        return quantiles[:, 0] if levels.ndim == 0 else quantiles

    @abstractmethod
    def _ppf(self, level: float) -> FloatArray: ...


class _ContinuousLaw(_Law):
    # a SciPy distribution frozen with parameters of shape (n,)
    def __init__(self, distribution: Any):
        self.distribution = distribution

    def cdf(self, t: Any) -> FloatArray:
        return np.asarray(self.distribution.cdf(t), dtype=np.float64)

    def sf(self, t: Any) -> FloatArray:
        return np.asarray(self.distribution.sf(t), dtype=np.float64)

    def _ppf(self, level: float) -> FloatArray:
        return np.asarray(self.distribution.ppf(level), dtype=np.float64)


class _DiscreteLaw(_Law):
    # values (n, k) of the statistic and their probabilities (n, k), at each of n θ
    def __init__(self, values: FloatArray, probabilities: FloatArray):
        order = np.argsort(values, axis=1)
        self.support = np.take_along_axis(values, order, axis=1)
        self.pmf = np.take_along_axis(probabilities, order, axis=1)
        self.cumulative = np.cumsum(self.pmf, axis=1)

    def cdf(self, t: Any) -> FloatArray:
        return np.asarray((self.pmf * (self.support <= np.asarray(t)[:, None])).sum(axis=1))

    def sf(self, t: Any) -> FloatArray:
        return np.asarray((self.pmf * (self.support >= np.asarray(t)[:, None])).sum(axis=1))

    def _ppf(self, level: float) -> FloatArray:
        reached = self.cumulative >= level
        values = self.support[np.arange(len(reached)), np.argmax(reached, axis=1)]
        return np.where(reached.any(axis=1), values, np.inf)


class _WeightedChiSquare2(_Law):
    # w_large Z1² + w_small Z2², by the quadrature in Heteroscedastic's docstring; the
    # integrand is even in u, so the nodes are mapped to [0, π/2] and the integral doubled
    _nodes, _weights = np.polynomial.legendre.leggauss(64)
    _sin, _cos = np.sin(np.pi / 4 * (_nodes + 1)), np.cos(np.pi / 4 * (_nodes + 1))
    _weights = _weights * (np.pi / 2) / np.sqrt(2 * np.pi)

    def __init__(self, w_large: FloatArray, w_small: FloatArray):
        self.w_large, self.w_small = w_large, w_small

    def cdf(self, t: Any) -> FloatArray:
        return self._integral(t, special.erf)

    def sf(self, t: Any) -> FloatArray:
        # P(Λ ≥ t) = P(|Z₁| ≥ a) + ∫ φ(z) P(w₂Z₂² ≥ t − w₁z²) dz over |z| < a, every term
        # positive, so small p-values keep their relative precision
        a = np.sqrt(np.maximum(np.asarray(t, dtype=np.float64), 0.0) / self.w_large)
        return np.asarray(special.erfc(a / np.sqrt(2)) + self._integral(t, special.erfc))

    def _integral(self, t: Any, inner: Any) -> FloatArray:
        # ∫ φ(z) inner(√((t − w₁z²)/(2w₂))) dz over |z| < a, with z = a sin u; at t = +inf
        # the quadrature is undefined and the integral is ∫ φ(z) inner(∞) dz = inner(∞)
        t = np.maximum(np.asarray(t, dtype=np.float64), 0.0)
        infinite = np.isposinf(t)
        t = np.where(infinite, 0.0, t)[:, None]
        a = np.sqrt(t / self.w_large[:, None])
        b = np.sqrt(t / (2 * self.w_small[:, None]))
        integrand = np.exp(-0.5 * (a * self._sin) ** 2) * inner(b * self._cos) * a * self._cos
        return np.asarray(np.where(infinite, inner(np.inf), integrand @ self._weights), np.float64)

    def _density(self, t: FloatArray) -> FloatArray:
        w1, w2 = self.w_large, self.w_small
        bessel = special.i0e(t * (1 / w2 - 1 / w1) / 4)
        return np.asarray(np.exp(-t / (2 * w1)) * bessel / (2 * np.sqrt(w1 * w2)))

    def _ppf(self, level: float) -> FloatArray:
        # Σ wₖZₖ² lies between w_small·χ²₂ and w_large·χ²₂: a bracket for Newton's method,
        # which falls back to bisection whenever a step would leave it
        quantile = stats.chi2(2).ppf(level)
        low, high = self.w_small * quantile, self.w_large * quantile
        t = (low + high) / 2
        done = np.zeros(len(t), dtype=bool)
        for _ in range(100):  # Newton converges in under 10 steps; bisection halves the bracket
            excess = self.cdf(t) - level
            low, high = np.where(excess < 0, t, low), np.where(excess < 0, high, t)
            step = t - excess / self._density(t)
            done |= np.abs(step - t) <= 1e-12 * t
            inside = (step > low) & (step < high)
            t = np.where(done, t, np.where(inside, step, (low + high) / 2))
            if done.all():
                break
        return np.asarray(t, dtype=np.float64)
