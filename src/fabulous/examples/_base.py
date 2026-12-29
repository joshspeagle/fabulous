import functools
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Generic, TypeVar

import numpy as np
from scipy import stats
from sklearn.utils import gen_batches

from fabulous._arrays import (
    FloatArray,
    as_levels,
    as_parameters,
    as_rng,
    check_paired,
    positive_int,
)
from fabulous.grid import Grid
from fabulous.results import ConfidenceSets
from fabulous.statistics import Statistic

# confidence_sets evaluates the statistic on blocks of about this many pairs, so that each
# float64 temporary stays near 32 MB
_BLOCK = 2**22
_StatisticAndLaw = tuple[
    Callable[[FloatArray, FloatArray], FloatArray], Callable[[FloatArray], Any]
]


_T = TypeVar("_T")


class _Named(Generic[_T]):
    # a model with statistics chosen by name, the first being the default; its statistics
    # take values in a discrete set at each θ when its observations are counts
    _statistics: dict[str, _T]
    _discrete = False
    evaluate: Callable[..., FloatArray]

    @property
    def statistic_names(self) -> tuple[str, ...]:
        """The statistics the example computes; the first is the default."""
        return tuple(self._statistics)

    def statistic(self, name: str | None = None) -> Statistic:
        """The statistic `evaluate` computes, as a `fab.Statistic` to calibrate.

        Parameters
        ----------
        name : str, optional
            One of `statistic_names`; the first by default.

        Returns
        -------
        Statistic
            λ(x; θ) = ``evaluate(theta, x, statistic=name)``, with ``discrete=True``
            when the example's observations are counts.

        Examples
        --------
        >>> from fabulous.examples import Counting
        >>> statistic = Counting().statistic()
        >>> statistic.discrete
        True
        >>> statistic.paired([[1.0]], [[3.0]]).round(3)  # θ = 1, n = 3
        array([0.935])
        """
        evaluate = functools.partial(self.evaluate, statistic=self._name(name))
        return Statistic(evaluate, discrete=self._discrete)

    def _name(self, statistic: str | None) -> str:
        name = self.statistic_names[0] if statistic is None else statistic
        if name not in self._statistics:
            raise ValueError(f"statistic must be one of {self.statistic_names}, got {name!r}")
        return name

    def _statistic(self, statistic: str | None) -> _T:
        return self._statistics[self._name(statistic)]


class _Example(_Named[_StatisticAndLaw], ABC):
    # A subclass sets theta_dim, prior and _statistics, which maps each statistic's name
    # to a pair (the statistic, its law at θ of shape (n, p)). A statistic takes x and θ
    # of broadcastable shapes (..., *event_shape) and (..., p) and returns shape (...).

    theta_dim: int
    prior: Any
    _statistics: dict[str, _StatisticAndLaw]

    @abstractmethod
    def simulate(
        self, theta: Any, *, rng: np.random.Generator | int | None = None
    ) -> FloatArray: ...

    def evaluate(self, theta: Any, x: Any, *, statistic: str | None = None) -> FloatArray:
        """The statistic λ(xᵢ; θᵢ), paired, computed exactly.

        Parameters
        ----------
        theta : array_like, shape (n, p)
            Parameter values, one per observation.
        x : array_like, shape (n, *event_shape)
            Observations, as `simulate` returns them.
        statistic : str, optional
            One of `statistic_names`; the first by default.

        Returns
        -------
        ndarray, shape (n,)
            λ(xᵢ; θᵢ), oriented so that larger means less agreement.

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> GaussianMean(1, prior_scale=1.0).evaluate([[0.5]], [[1.0]])
        array([0.])
        """
        function, _ = self._statistic(statistic)
        x_array = self._observations(x)
        theta_array = self._parameters(theta)
        check_paired(theta_array, x_array)
        return function(x_array, theta_array)

    def law(self, theta: Any, *, statistic: str | None = None) -> Any:
        """The exact law of Λ_θ = λ(X; θ), X ~ F_θ, at each θ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        statistic : str, optional
            One of `statistic_names`; the first by default.

        Returns
        -------
        law
            An object with, for t of shape (n,) paired with θ:

            * ``cdf(t)``: P(Λ_θᵢ ≤ tᵢ), shape (n,); the coverage at θᵢ of a set with
              cutoff tᵢ;
            * ``sf(t)``: G(tᵢ ∣ θᵢ) = P(Λ_θᵢ ≥ tᵢ), shape (n,); the exact p-value;
            * ``ppf(level)``: c_α(θᵢ) = inf{t : P(Λ_θᵢ ≤ t) ≥ 1 − α}, shape (n,) for one
              level or (n, k) for k levels;
            * for `Counting`, ``support`` and ``pmf``, shape (n, k): the values of the
              statistic, sorted, and their probabilities.

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> law = GaussianMean(1).law([[0.0], [1.0]])
        >>> law.ppf([0.68, 0.95]).shape
        (2, 2)
        >>> law.sf(law.ppf(0.9)).round(6)
        array([0.1, 0.1])
        """
        _, law = self._statistic(statistic)
        return law(self._parameters(theta))

    def critical_value(self, theta: Any, level: Any, *, statistic: str | None = None) -> FloatArray:
        """The exact critical value c_α(θ) = inf{t : P(Λ_θ ≤ t) ≥ 1 − α} at each θ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        level : float or sequence of float
            Confidence levels 1 − α, in (0, 1).
        statistic : str, optional

        Returns
        -------
        ndarray, shape (n,) for one level or (n, k) for k levels

        Examples
        --------
        >>> from fabulous.examples import Heteroscedastic
        >>> Heteroscedastic(1).critical_value([[0.0]], 0.95).round(4)  # 0.3² × 3.8415
        array([0.3457])
        """
        return np.asarray(self.law(theta, statistic=statistic).ppf(level), dtype=np.float64)

    def confidence_sets(
        self, grid: Grid, x: Any, level: Any, *, statistic: str | None = None
    ) -> ConfidenceSets:
        """The exact Neyman sets {θⱼ : λ(xᵢ; θⱼ) ≤ c_α(θⱼ)} on a grid.

        Parameters
        ----------
        grid : Grid
            m points of dimension ``theta_dim``.
        x : array_like, shape (n, *event_shape)
        level : float or sequence of float
            Confidence levels 1 − α.
        statistic : str, optional

        Returns
        -------
        ConfidenceSets
            Masks of shape (n, k, m) for k levels, as `Calibrator.confidence_sets` returns.
            They decide membership on the grid only, so their ``contains`` raises.

        Warns
        -----
        GridWarning
            As `ConfidenceSets` does.

        Notes
        -----
        Costs n · m evaluations of the statistic, made in blocks of about four million
        pairs, after the law at all m grid points.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> from fabulous.examples import Counting
        >>> model = Counting(signal=1.0, background=0.0, theta_max=5.0)
        >>> grid = fab.Grid.regular([0, 5], n=5001, support=[0, np.inf])  # θ ≥ 0
        >>> sets = model.confidence_sets(grid, [[0.0]], 0.9)
        >>> round(float(sets.points(0, 0.9).max()), 3)  # Feldman and Cousins (1998): 2.44
        2.435
        """
        if not isinstance(grid, Grid) or grid.dim != self.theta_dim:
            raise TypeError(f"grid must be a Grid of dimension {self.theta_dim}, got {grid!r}")
        function, _ = self._statistic(statistic)
        levels = np.atleast_1d(as_levels("level", level)).copy()
        cutoffs = self.critical_value(grid.points, levels, statistic=statistic)  # (m, k)
        x_array = self._observations(x)
        n, m = len(x_array), len(grid)
        mask = np.empty((n, len(levels), m), dtype=bool)
        theta = grid.points[None]
        for rows in gen_batches(n, max(1, _BLOCK // m)):
            values = function(x_array[rows, None], theta)  # (rows, m)
            mask[rows] = values[:, None, :] <= cutoffs.T[None]
        return ConfidenceSets._trusted(mask, grid, levels, None, None)

    def _parameters(self, theta: Any) -> FloatArray:
        return as_parameters("theta", theta, dim=self.theta_dim)

    def _observations(self, x: Any) -> FloatArray:
        # every example observes one point of the same dimension as θ
        return as_parameters("x", x, dim=self.theta_dim)


class _NormalPrior:
    def __init__(self, dim: int, scale: float):
        self.dim, self.scale = dim, scale

    def log_prob(self, theta: Any) -> FloatArray:
        array = as_parameters("theta", theta, dim=self.dim)
        return np.asarray(stats.norm(0, self.scale).logpdf(array).sum(axis=1), np.float64)

    def sample(self, m: int, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        return self.scale * as_rng("rng", rng).standard_normal((positive_int("m", m), self.dim))


class _UniformPrior:
    def __init__(self, low: FloatArray, high: FloatArray):
        self.low, self.high = low, high

    def log_prob(self, theta: Any) -> FloatArray:
        array = as_parameters("theta", theta, dim=len(self.low))
        logpdf = stats.uniform(self.low, self.high - self.low).logpdf(array)
        return np.asarray(logpdf.sum(axis=1), np.float64)

    def sample(self, m: int, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        size = (positive_int("m", m), len(self.low))
        return as_rng("rng", rng).uniform(self.low, self.high, size=size)


def _finite(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a number, got {value!r}") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(name: str, value: Any, *, allow_zero: bool = False) -> float:
    number = _finite(name, value)
    if number < 0 or (number == 0 and not allow_zero):
        expected = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {expected} number, got {value!r}")
    return number
