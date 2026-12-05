"""Models with exact answers, shared by the tests and the tutorials."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import special, stats

from fabulous._arrays import FloatArray, as_float64, as_parameters, as_rng, positive_int
from fabulous.grid import Grid

__all__ = ["Counting", "GaussianMean", "Heteroscedastic"]


class _Example(ABC):
    # a subclass sets theta_dim, prior and statistics, which maps the name of each
    # statistic it knows to a pair (the paired statistic, its law at an array of θ)

    theta_dim: int
    prior: Any
    statistics: dict[str, tuple[Callable[..., FloatArray], Callable[[FloatArray], Any]]]

    @abstractmethod
    def simulate(
        self, theta: Any, *, rng: np.random.Generator | int | None = None
    ) -> FloatArray: ...

    def evaluate(self, x: Any, theta: Any, *, statistic: str | None = None) -> FloatArray:
        """The statistic λ(xᵢ; θᵢ), paired, computed exactly.

        Parameters
        ----------
        x : array_like, shape (n, *event_shape)
            Observations, as `simulate` returns them.
        theta : array_like, shape (n, p)
            Parameter values, one per observation.
        statistic : str, optional
            The name of the statistic, one of ``statistics``; the first by default.

        Returns
        -------
        ndarray, shape (n,)
            λ(xᵢ; θᵢ), oriented so that larger means less agreement.

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> GaussianMean(1, prior_scale=1.0).evaluate([[1.0]], [[0.5]])
        array([0.])
        """
        function, _ = self._statistic(statistic)
        x_array = np.asarray(x, dtype=np.float64)
        theta_array = self._parameters(theta)
        if x_array.shape[:1] != theta_array.shape[:1]:
            raise ValueError(
                f"x and theta must have the same number of rows, got {x_array.shape[0]} "
                f"and {theta_array.shape[0]}"
            )
        return function(x_array, theta_array)

    def critical_value(
        self, theta: Any, level: float, *, statistic: str | None = None
    ) -> FloatArray:
        """The exact critical value c_α(θ) = inf{t : P(Λ_θ ≤ t) ≥ 1 − α} at each θ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        level : float
            The confidence level 1 − α, in (0, 1).
        statistic : str, optional
            The name of the statistic; the first of ``statistics`` by default.

        Returns
        -------
        ndarray, shape (n,)

        Examples
        --------
        >>> from fabulous.examples import Heteroscedastic
        >>> Heteroscedastic(1).critical_value([[0.0]], 0.95).round(4)  # 0.3² × 3.8415
        array([0.3457])
        """
        _, law = self._statistic(statistic)
        return np.asarray(law(self._parameters(theta)).ppf(_check_level(level)), np.float64)

    def cdf(self, t: Any, theta: Any, *, statistic: str | None = None) -> FloatArray:
        """P(Λ_θᵢ ≤ tᵢ), paired: the coverage at θᵢ of a set built with cutoff tᵢ.

        Parameters
        ----------
        t : array_like, shape (n,)
        theta : array_like, shape (n, p)
        statistic : str, optional

        Returns
        -------
        ndarray, shape (n,)

        Examples
        --------
        >>> from fabulous.examples import Counting
        >>> model = Counting()
        >>> c = model.critical_value([[1.0]], 0.9)
        >>> bool(model.cdf(c, [[1.0]])[0] >= 0.9)
        True
        """
        _, law = self._statistic(statistic)
        return np.asarray(law(self._parameters(theta)).cdf(as_float64("t", t)), np.float64)

    def survival(self, t: Any, theta: Any, *, statistic: str | None = None) -> FloatArray:
        """G(tᵢ ∣ θᵢ) = P(Λ_θᵢ ≥ tᵢ), paired: the exact p-value of a statistic tᵢ.

        Parameters
        ----------
        t : array_like, shape (n,)
        theta : array_like, shape (n, p)
        statistic : str, optional

        Returns
        -------
        ndarray, shape (n,)

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> model = GaussianMean(1)
        >>> c = model.critical_value([[0.0]], 0.9)
        >>> model.survival(c, [[0.0]]).round(6)
        array([0.1])
        """
        _, law = self._statistic(statistic)
        return np.asarray(law(self._parameters(theta)).sf(as_float64("t", t)), np.float64)

    def confidence_sets(
        self, x: Any, grid: Grid, level: float, *, statistic: str | None = None
    ) -> Any:
        """The exact Neyman sets {θⱼ : λ(xᵢ; θⱼ) ≤ c_α(θⱼ)} on a grid.

        Parameters
        ----------
        x : array_like, shape (n, *event_shape)
        grid : Grid
            m points of dimension ``theta_dim``.
        level : float
            The confidence level 1 − α.
        statistic : str, optional

        Returns
        -------
        ndarray of bool, shape (n, m)

        Notes
        -----
        Costs n · m evaluations of the statistic, held in memory at once.

        Examples
        --------
        >>> import fabulous as fab
        >>> from fabulous.examples import Counting
        >>> model = Counting(signal=1.0, background=0.0, theta_max=5.0)
        >>> grid = fab.Grid.regular([0, 5], n=5001)
        >>> inside = model.confidence_sets([[0.0]], grid, 0.9)[0]
        >>> round(float(grid.points[inside].max()), 3)  # Feldman and Cousins (1998): 2.44
        2.435
        """
        if not isinstance(grid, Grid) or grid.dim != self.theta_dim:
            raise TypeError(f"grid must be a Grid of dimension {self.theta_dim}, got {grid!r}")
        x_array = np.asarray(x, dtype=np.float64)
        n, m = len(x_array), len(grid)
        cutoffs = self.critical_value(grid.points, level, statistic=statistic)
        values = self.evaluate(
            np.repeat(x_array, m, axis=0), np.tile(grid.points, (n, 1)), statistic=statistic
        )
        return values.reshape(n, m) <= cutoffs

    def _statistic(
        self, statistic: str | None
    ) -> tuple[Callable[..., FloatArray], Callable[[FloatArray], Any]]:
        name = next(iter(self.statistics)) if statistic is None else statistic
        if name not in self.statistics:
            raise ValueError(f"statistic must be one of {list(self.statistics)}, got {name!r}")
        return self.statistics[name]

    def _parameters(self, theta: Any) -> FloatArray:
        array = as_parameters("theta", theta)
        if array.shape[1] != self.theta_dim:
            raise ValueError(
                f"theta must have shape (n, {self.theta_dim}), got shape {array.shape}"
            )
        return array


class GaussianMean(_Example):
    """The mean of a Gaussian with known variance, under a conjugate Gaussian prior.

    X ∣ θ ~ N(θ, σ²I) in p dimensions, with prior θ ~ N(0, τ²I). The posterior is
    N(kx, kσ²I) with shrinkage k = τ²/(τ² + σ²). With it, the Waldo statistic is
    λ = ‖kx − θ‖²/(kσ²) and the log-posterior statistic is
    λ = −log π(θ ∣ x) = (p/2) log(2πkσ²) + ‖kx − θ‖²/(2kσ²). Since
    kX − θ ~ N((k − 1)θ, k²σ²I), both are affine in a noncentral χ² with p degrees of
    freedom and noncentrality (1 − k)²‖θ‖²/(k²σ²):

        Λ_θ(waldo) ~ k · χ²_p(nc),    Λ_θ(log_posterior) ~ (p/2) log(2πkσ²) + (k/2) · χ²_p(nc).

    Parameters
    ----------
    dim : int
        The number of parameters p.
    sigma : float
        The noise standard deviation σ.
    prior_scale : float
        The prior standard deviation τ.

    Attributes
    ----------
    theta_dim : int
    prior : the prior N(0, τ²I), with ``log_prob(theta)`` and ``sample(m, *, rng)``
    posterior : the exact posterior, with ``log_prob(theta, x)`` and ``sample(n, x, *, rng)``
    statistics : the statistics with exact laws, ``"waldo"`` and ``"log_posterior"``

    Examples
    --------
    >>> from fabulous.examples import GaussianMean
    >>> model = GaussianMean(2, sigma=1.0, prior_scale=1.0)
    >>> x = model.simulate([[0.0, 0.0]], rng=0)
    >>> model.posterior.sample(3, x, rng=0).shape
    (1, 3, 2)
    """

    def __init__(self, dim: int = 1, *, sigma: float = 1.0, prior_scale: float = 2.0):
        self.theta_dim = positive_int("dim", dim)
        self.sigma = _positive("sigma", sigma)
        self.prior_scale = _positive("prior_scale", prior_scale)
        self.shrinkage = self.prior_scale**2 / (self.prior_scale**2 + self.sigma**2)
        self.prior = _NormalPrior(self.theta_dim, self.prior_scale)
        self.posterior = _GaussianPosterior(self.shrinkage, np.sqrt(self.shrinkage) * self.sigma)
        self.statistics = {
            "waldo": (self._waldo, self._waldo_law),
            "log_posterior": (self._log_posterior, self._log_posterior_law),
        }

    def simulate(self, theta: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        """Draw one observation x ~ N(θᵢ, σ²I) at each θᵢ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        rng : numpy.random.Generator, int or None, optional

        Returns
        -------
        ndarray, shape (n, p)

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> GaussianMean(2).simulate([[0.0, 0.0], [1.0, 1.0]], rng=0).shape
        (2, 2)
        """
        theta_array = self._parameters(theta)
        return theta_array + self.sigma * as_rng(rng).standard_normal(theta_array.shape)

    def _waldo(self, x: FloatArray, theta: FloatArray) -> FloatArray:
        return _squared_norm(self.shrinkage * x - theta) / (self.shrinkage * self.sigma**2)

    def _log_posterior(self, x: FloatArray, theta: FloatArray) -> FloatArray:
        return -self.posterior.log_prob(theta, x)

    def _noncentral(self, theta: FloatArray, scale: float, loc: float = 0.0) -> Any:
        k, sigma = self.shrinkage, self.sigma
        nc = (1 - k) ** 2 * _squared_norm(theta) / (k * sigma) ** 2
        return stats.ncx2(self.theta_dim, nc, loc=loc, scale=scale)

    def _waldo_law(self, theta: FloatArray) -> Any:
        return self._noncentral(theta, scale=self.shrinkage)

    def _log_posterior_law(self, theta: FloatArray) -> Any:
        variance = self.shrinkage * self.sigma**2
        loc = 0.5 * self.theta_dim * np.log(2 * np.pi * variance)
        return self._noncentral(theta, scale=self.shrinkage / 2, loc=loc)


class Heteroscedastic(_Example):
    """A Gaussian whose noise grows with |θ|, so the law of the statistic varies strongly.

    X ∣ θ ~ N(θ, diag σ(θ)²) with σ(θ) = 0.3 + 0.2|θ| on each axis, θ uniform on
    [−5, 5]^p, and the statistic λ(x; θ) = ‖x − θ‖². Under θ it is the weighted sum
    Σₖ σₖ(θ)² Zₖ² of independent squared standard normals. For p = 1 that is a scaled
    χ²₁. For p = 2 its distribution function is the integral, with w₁ ≥ w₂ the two
    weights and a = √(t/w₁),

        P(Λ_θ ≤ t) = ∫_{−π/2}^{π/2} φ(a sin u) erf(√(t/(2w₂)) cos u) a cos u du,

    whose integrand is smooth; 64-point Gauss–Legendre quadrature computes it to
    about 1e-13 at the levels used here (|t|/w₁ ≤ 14), and the critical value is found
    by bisection to a relative precision of 1e-12.

    Parameters
    ----------
    dim : int
        The number of parameters p, 1 or 2.

    Attributes
    ----------
    theta_dim : int
    prior : the uniform prior on [−5, 5]^p, with ``log_prob(theta)`` and ``sample(m, *, rng)``
    statistics : the statistic with an exact law, ``"distance"``

    Examples
    --------
    >>> from fabulous.examples import Heteroscedastic
    >>> model = Heteroscedastic(2)
    >>> model.critical_value([[0.0, 0.0], [3.0, -1.0]], 0.9).round(3)
    array([0.414, 2.524])
    """

    def __init__(self, dim: int = 1):
        if dim not in (1, 2):
            raise ValueError(f"dim must be 1 or 2, got {dim!r}")
        self.theta_dim = dim
        self.prior = _UniformPrior(np.full(dim, -5.0), np.full(dim, 5.0))
        self.statistics = {"distance": (_squared_distance, self._law)}

    def simulate(self, theta: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        """Draw one observation x ~ N(θᵢ, diag σ(θᵢ)²) at each θᵢ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        rng : numpy.random.Generator, int or None, optional

        Returns
        -------
        ndarray, shape (n, p)

        Examples
        --------
        >>> from fabulous.examples import Heteroscedastic
        >>> Heteroscedastic(1).simulate([[0.0], [1.0]], rng=0).shape
        (2, 1)
        """
        theta_array = self._parameters(theta)
        noise = as_rng(rng).standard_normal(theta_array.shape)
        return theta_array + (0.3 + 0.2 * np.abs(theta_array)) * noise

    def _law(self, theta: FloatArray) -> Any:
        weights = (0.3 + 0.2 * np.abs(theta)) ** 2
        if self.theta_dim == 1:
            return stats.chi2(1, scale=weights[:, 0])
        return _WeightedChiSquare2(weights.max(axis=1), weights.min(axis=1))


class Counting(_Example):
    """A Poisson count with known background: a discrete statistic with exact cutoffs.

    X ∣ θ ~ Poisson(b + sθ) with θ ≥ 0, θ uniform on [0, θ_max], and the likelihood-ratio
    statistic λ(x; θ) = 2[ℓ(θ̂) − ℓ(θ)], with ℓ(θ) = x log μ(θ) − μ(θ), μ(θ) = b + sθ and
    the bounded maximum likelihood θ̂ = max(0, (x − b)/s). Its law under θ is computed
    by summing Poisson probabilities over x = 0, 1, …, up to a count whose upper tail
    probability is below 1e-15. The Neyman sets of this statistic are the intervals of
    Feldman and Cousins (1998).

    Parameters
    ----------
    signal : float
        The signal scale s > 0.
    background : float
        The background mean b ≥ 0.
    theta_max : float
        The upper end of the prior's support.

    Attributes
    ----------
    theta_dim : int
        Always 1.
    prior : the uniform prior on [0, θ_max], with ``log_prob(theta)`` and ``sample(m, *, rng)``
    statistics : the statistic with an exact law, ``"likelihood_ratio"``

    Examples
    --------
    >>> from fabulous.examples import Counting
    >>> model = Counting(signal=4.0, background=1.0)
    >>> x = model.simulate([[0.5], [2.0]], rng=0)
    >>> x.shape
    (2, 1)
    """

    def __init__(self, *, signal: float = 4.0, background: float = 1.0, theta_max: float = 5.0):
        self.signal = _positive("signal", signal)
        self.background = _positive("background", background, allow_zero=True)
        self.theta_max = _positive("theta_max", theta_max)
        self.theta_dim = 1
        self.prior = _UniformPrior(np.zeros(1), np.full(1, self.theta_max))
        self.statistics = {"likelihood_ratio": (self._likelihood_ratio, self._law)}

    def simulate(self, theta: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        """Draw one count x ~ Poisson(b + sθᵢ) at each θᵢ.

        Parameters
        ----------
        theta : array_like, shape (n, 1)
            Values of θ ≥ 0.
        rng : numpy.random.Generator, int or None, optional

        Returns
        -------
        ndarray, shape (n, 1)
            The counts, as float64.

        Examples
        --------
        >>> from fabulous.examples import Counting
        >>> Counting().simulate([[0.0], [1.0], [2.0]], rng=0).shape
        (3, 1)
        """
        mean = self._mean(self._parameters(theta))
        return as_rng(rng).poisson(mean).astype(np.float64)

    def _mean(self, theta: FloatArray) -> FloatArray:
        if (theta < 0).any():
            raise ValueError("theta must be nonnegative for Counting")
        return self.background + self.signal * theta

    def _likelihood_ratio(self, x: FloatArray, theta: FloatArray) -> FloatArray:
        mean = self._mean(theta)
        best = np.maximum(self.background, x)
        value = special.xlogy(x, best) - best - special.xlogy(x, mean) + mean
        return np.asarray(2 * value[:, 0], dtype=np.float64)

    def _law(self, theta: FloatArray) -> "_DiscreteLaw":
        mean = self._mean(theta)
        top = int(stats.poisson(mean.max()).isf(1e-15)) + 1
        counts = np.arange(top + 1, dtype=np.float64)[None, :]
        values = self._likelihood_ratio(
            np.broadcast_to(counts, (len(theta), top + 1)).reshape(-1, 1),
            np.repeat(theta, top + 1, axis=0),
        ).reshape(len(theta), top + 1)
        return _DiscreteLaw(values, stats.poisson(mean).pmf(counts))


class _DiscreteLaw:
    # the law of a statistic with values (n, k) and probabilities (n, k) at each of n θ
    def __init__(self, values: FloatArray, probabilities: FloatArray):
        order = np.argsort(values, axis=1)
        self.values = np.take_along_axis(values, order, axis=1)
        self.cumulative = np.cumsum(np.take_along_axis(probabilities, order, axis=1), axis=1)
        self.probabilities = np.take_along_axis(probabilities, order, axis=1)

    def ppf(self, level: float) -> FloatArray:
        reached = self.cumulative >= level
        index = np.argmax(reached, axis=1)
        values = self.values[np.arange(len(index)), index]
        return np.where(reached.any(axis=1), values, np.inf)

    def cdf(self, t: FloatArray) -> FloatArray:
        return (self.probabilities * (self.values <= t[:, None])).sum(axis=1)

    def sf(self, t: FloatArray) -> FloatArray:
        return (self.probabilities * (self.values >= t[:, None])).sum(axis=1)


class _WeightedChiSquare2:
    # w_large Z1² + w_small Z2², by the quadrature in Heteroscedastic's docstring
    nodes, node_weights = np.polynomial.legendre.leggauss(64)

    def __init__(self, w_large: FloatArray, w_small: FloatArray):
        self.w_large, self.w_small = w_large, w_small

    def cdf(self, t: FloatArray) -> FloatArray:
        t = np.maximum(t, 0.0)[:, None]
        u = np.pi / 4 * (self.nodes + 1)  # nodes on [0, π/2]; the integrand is even in u
        a = np.sqrt(t / self.w_large[:, None])
        b = np.sqrt(t / (2 * self.w_small[:, None]))
        integrand = stats.norm.pdf(a * np.sin(u)) * special.erf(b * np.cos(u)) * a * np.cos(u)
        return np.asarray(2 * (np.pi / 4) * (integrand @ self.node_weights), np.float64)

    def sf(self, t: FloatArray) -> FloatArray:
        return 1.0 - self.cdf(t)

    def ppf(self, level: float) -> FloatArray:
        # Σ wₖZₖ² lies between w_small·χ²₂ and w_large·χ²₂
        quantile = stats.chi2(2).ppf(level)
        low, high = self.w_small * quantile, self.w_large * quantile
        for _ in range(60):
            middle = (low + high) / 2
            below = self.cdf(middle) < level
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        return np.asarray(high, np.float64)


class _NormalPrior:
    def __init__(self, dim: int, scale: float):
        self.dim, self.scale = dim, scale

    def log_prob(self, theta: Any) -> FloatArray:
        array = as_parameters("theta", theta)
        return np.asarray(stats.norm(0, self.scale).logpdf(array).sum(axis=1), np.float64)

    def sample(self, m: int, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        return self.scale * as_rng(rng).standard_normal((positive_int("m", m), self.dim))


class _UniformPrior:
    def __init__(self, low: FloatArray, high: FloatArray):
        self.low, self.high = low, high

    def log_prob(self, theta: Any) -> FloatArray:
        array = as_parameters("theta", theta)
        inside = ((array >= self.low) & (array <= self.high)).all(axis=1)
        return np.where(inside, -np.log(self.high - self.low).sum(), -np.inf)

    def sample(self, m: int, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        size = (positive_int("m", m), len(self.low))
        return as_rng(rng).uniform(self.low, self.high, size=size)


class _GaussianPosterior:
    # the posterior N(shrinkage · x, scale² I) of GaussianMean
    def __init__(self, shrinkage: float, scale: float):
        self.shrinkage, self.scale = shrinkage, scale

    def log_prob(self, theta: Any, x: Any) -> FloatArray:
        theta_array = as_parameters("theta", theta)
        x_array = np.asarray(x, dtype=np.float64)
        logpdf = stats.norm(self.shrinkage * x_array, self.scale).logpdf(theta_array)
        return np.asarray(logpdf.sum(axis=1), np.float64)

    def sample(self, n: int, x: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        x_array = np.asarray(x, dtype=np.float64)
        noise = as_rng(rng).standard_normal((len(x_array), positive_int("n", n), x_array.shape[1]))
        return self.shrinkage * x_array[:, None, :] + self.scale * noise


def _squared_norm(array: FloatArray) -> FloatArray:
    return np.asarray(np.einsum("ij,ij->i", array, array), np.float64)


def _squared_distance(x: FloatArray, theta: FloatArray) -> FloatArray:
    return _squared_norm(x - theta)


def _positive(name: str, value: Any, *, allow_zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a number, got {value!r}") from error
    if not np.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        expected = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {expected} number, got {value!r}")
    return number


def _check_level(level: float) -> float:
    number = float(level)
    if not 0 < number < 1:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    return number
