"""Coverage and power diagnostics of any region method (spec §10)."""

import abc
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special, stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from fabulous import plot as plotting
from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_float64,
    as_levels,
    as_parameters,
    as_rng,
    check_paired,
    positive_int,
    warn_reuse,
)
from fabulous.calibration.backends import _BOOSTING
from fabulous.grid import _as_grid
from fabulous.results import ConfidenceSets
from fabulous.statistics import LogPosterior

__all__ = [
    "CoverageBins",
    "CoverageReport",
    "ExpectedCoverageReport",
    "PowerReport",
    "coverage",
    "coverage_exact",
    "expected_coverage",
    "hpd_indicators",
    "power",
    "power_exact",
]

# The confidence of the Clopper–Pearson intervals and the central probability of the
# bootstrap bands: two-sided 95%, the convention of a report read by eye (S11)
_BAND = 0.95


class CoverageBins(NamedTuple):
    """The binned estimate of coverage: a partition of θ at quantiles of each axis.

    Attributes
    ----------
    edges : tuple of ndarray
        The inner cell edges along each axis, quantiles of the diagnostic θ; in one
        dimension the cells hold equal counts.
    size : ndarray of int, shape (c,)
        The number of indicators in each cell, in C order over the axes' cells.
    estimate, lower, upper : ndarray, shape (c,)
        The fraction covered and its two-sided 95% Clopper–Pearson interval, an exact
        statement about the average of C(θ) over the cell; NaN for an empty cell.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(1000, 1))
    >>> covered = rng.uniform(size=1000) < 0.9
    >>> bins = fab.coverage(covered, theta, level=0.9, bins=4, n_boot=2, rng=1).bins
    >>> bins.size.tolist()
    [250, 250, 250, 250]
    """

    edges: tuple[FloatArray, ...]
    size: npt.NDArray[np.int64]
    estimate: FloatArray
    lower: FloatArray
    upper: FloatArray


class _Report(abc.ABC):
    # a quantity estimated at each θ, with its band, for regions of a nominal level
    def __init__(
        self, theta: Any, estimate: Any, lower: Any, upper: Any, level: float, *, axes: Any
    ):
        self.theta = as_parameters("theta", theta)
        self.axes = _report_axes(axes, self.theta.shape[1])
        k = len(self.theta)
        self.estimate, self.lower, self.upper = (
            _per_point(name, value, k)
            for name, value in (("estimate", estimate), ("lower", lower), ("upper", upper))
        )
        self.level = float(as_levels("level", level))

    @abc.abstractmethod
    def summary(self) -> str: ...

    def _labels(self) -> tuple[str, ...]:
        # the names of θ's columns, θ1 for the parameter's first, that plots and summaries use
        return tuple(f"θ{j + 1}" for j in self.axes)

    def _at(self, theta: FloatArray) -> str:
        # "θ = [..]" over all the parameter's columns in order, "(θ2, θ4) = [..]" otherwise
        where = "θ" if self.axes == tuple(range(len(self.axes))) else ", ".join(self._labels())
        if len(self.axes) > 1 and where != "θ":
            where = f"({where})"
        return f"{where} = {np.array2string(theta, precision=3)}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.summary()})"


class CoverageReport(_Report):
    """The estimated coverage C(θ) = P(θ ∈ R(X) ∣ θ) of a region method, with bands.

    Parameters
    ----------
    theta : array_like, shape (k, p)
        The parameter values at which coverage is reported.
    estimate, lower, upper : array_like, shape (k,)
        The estimate of C(θ) and its band.
    level : float
        The nominal level of the regions.
    bins : CoverageBins, optional
        The binned estimate, for reports of `coverage`.
    axes : sequence of int, optional
        The parameter's columns that ``theta``'s are, for a report over chosen axes
        (`coverage`'s ``axes``); 0, …, p − 1 by default.

    Attributes
    ----------
    theta : ndarray, shape (k, p)
    estimate, lower, upper : ndarray, shape (k,)
    level : float
    bins : CoverageBins or None
    axes : tuple of int

    Examples
    --------
    >>> import fabulous as fab
    >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.85, 0.6], [0.95, 0.8], 0.9)
    >>> report.undercovered()
    array([[1.]])
    >>> print(report.summary())
    nominal 0.900, mean 0.800, minimum 0.700 at θ = [1.], under-covering 1 of 2 (50.0%)
    """

    def __init__(
        self,
        theta: Any,
        estimate: Any,
        lower: Any,
        upper: Any,
        level: float,
        bins: CoverageBins | None = None,
        *,
        axes: Any = None,
    ):
        super().__init__(theta, estimate, lower, upper, level, axes=axes)
        self.bins = bins

    def undercovered(self, tol: float = 0.0) -> FloatArray:
        """The θ whose upper band is below the nominal level minus ``tol``, shape (u, p).

        A screening flag for where to look, not a test with a stated error rate.

        Parameters
        ----------
        tol : float, optional
            A margin below the nominal level, nonnegative.

        Returns
        -------
        ndarray, shape (u, p)

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9)
        >>> report.undercovered(tol=0.05)
        array([[1.]])
        """
        if not tol >= 0:
            raise ValueError(f"tol must be nonnegative, got {tol!r}")
        return self.theta[self._below(tol)]

    def _below(self, tol: float) -> BoolArray:
        # the screening flag of undercovered, which plot marks too
        return self.upper < self.level - tol

    def plot(self, *, ax: Any = None) -> Any:
        """Draw the estimate, its band and the nominal level: `fabulous.plot.coverage`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Where to draw; a new axis by default.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9)
        >>> ax = report.plot()
        """
        return plotting.coverage(self, ax=ax)

    def worst(self) -> tuple[FloatArray, float]:
        """The θ of lowest estimated coverage and its estimate.

        Returns
        -------
        theta : ndarray, shape (p,)
        estimate : float

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9)
        >>> report.worst()
        (array([1.]), 0.7)
        """
        i = int(np.argmin(self.estimate))
        return self.theta[i].copy(), float(self.estimate[i])

    def summary(self) -> str:
        """A one-line summary: nominal level, mean and minimum estimate, under-covering θ.

        Returns
        -------
        str

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0]], [0.91], [0.9], [0.92], 0.9)
        >>> report.summary()
        'nominal 0.900, mean 0.910, minimum 0.910 at θ = [0.], under-covering 0 of 1 (0.0%)'
        """
        theta, minimum = self.worst()
        under = len(self.undercovered())
        return (
            f"nominal {self.level:.3f}, mean {self.estimate.mean():.3f}, minimum "
            f"{minimum:.3f} at {self._at(theta)}, under-covering "
            f"{under} of {len(self.theta)} ({under / len(self.theta):.1%})"
        )


class PowerReport(_Report):
    """The expected volume V(θ) = E[|R(X)| ∣ θ] of a region method's sets, with bands.

    By Pratt's identity, V(θ) = ∫ P(θ′ ∈ R(X) ∣ θ) dθ′, the probability of covering each
    value θ′ integrated over them: of two methods that cover at the nominal level, the one
    of smaller expected volume covers false values less often on average over them, which
    is more power on average, not against every alternative.

    Parameters
    ----------
    theta : array_like, shape (k, p)
        The parameter values at which the volume is reported.
    estimate, lower, upper : array_like, shape (k,)
        The estimate of V(θ) and its band.
    level : float
        The nominal level of the regions.
    axes : sequence of int, optional
        The parameter's columns that ``theta``'s are, for a report over chosen axes
        (`coverage`'s ``axes``); 0, …, p − 1 by default.

    Attributes
    ----------
    theta : ndarray, shape (k, p)
    estimate, lower, upper : ndarray, shape (k,)
    level : float
    axes : tuple of int

    Examples
    --------
    >>> import fabulous as fab
    >>> report = fab.PowerReport([[0.0], [1.0]], [2.0, 3.0], [1.9, 2.8], [2.1, 3.2], 0.9)
    >>> print(report.summary())
    nominal 0.900, mean volume 2.5, largest 3 at θ = [1.]
    """

    def __init__(
        self, theta: Any, estimate: Any, lower: Any, upper: Any, level: float, *, axes: Any = None
    ):
        super().__init__(theta, estimate, lower, upper, level, axes=axes)

    def plot(self, *, ax: Any = None) -> Any:
        """Draw the expected volume and its band: `fabulous.plot.power`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Where to draw; a new axis by default.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> report = fab.PowerReport([[0.0], [1.0]], [2.0, 3.0], [1.9, 2.8], [2.1, 3.2], 0.9)
        >>> ax = report.plot()
        """
        return plotting.power(self, ax=ax)

    def worst(self) -> tuple[FloatArray, float]:
        """The θ of largest expected volume and its estimate.

        Returns
        -------
        theta : ndarray, shape (p,)
        estimate : float

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.PowerReport([[0.0], [1.0]], [2.0, 3.0], [1.9, 2.8], [2.1, 3.2], 0.9)
        >>> report.worst()
        (array([1.]), 3.0)
        """
        i = int(np.argmax(self.estimate))
        return self.theta[i].copy(), float(self.estimate[i])

    def summary(self) -> str:
        """A one-line summary: nominal level, mean and largest expected volume.

        Returns
        -------
        str

        Examples
        --------
        >>> import fabulous as fab
        >>> fab.PowerReport([[0.0]], [2.0], [1.9], [2.1], 0.9).summary()
        'nominal 0.900, mean volume 2, largest 2 at θ = [0.]'
        """
        theta, largest = self.worst()
        return (
            f"nominal {self.level:.3f}, mean volume {self.estimate.mean():.4g}, largest "
            f"{largest:.4g} at {self._at(theta)}"
        )


class ExpectedCoverageReport:
    """The coverage of a region method averaged over held-out pairs, at each nominal level.

    At each level 1 − α the estimate is the fraction of the n held-out pairs whose
    region covers θᵢ, an unbiased estimate of the expected coverage
    E_θ[C(θ)] = P(θ ∈ R(X)) under the pairs' distribution of θ; ``lower`` and ``upper``
    are its two-sided 95% Clopper–Pearson interval, exact at each level separately. It
    is a marginal check: a method can meet it while covering less than nominal at some θ,
    which `coverage` estimates.

    Parameters
    ----------
    levels : array_like, shape (L,)
        The nominal levels.
    estimate, lower, upper : array_like, shape (L,)
        The fraction covered at each level and its interval.
    n : int
        The number of held-out pairs.

    Attributes
    ----------
    levels, estimate, lower, upper : ndarray, shape (L,)
    n : int

    Examples
    --------
    >>> import fabulous as fab
    >>> report = fab.ExpectedCoverageReport(
    ...     [0.68, 0.9], [0.7, 0.85], [0.66, 0.82], [0.74, 0.88], 500
    ... )
    >>> print(report.summary())
    500 pairs; below nominal at 1 of 2 levels: 0.9 (0.850, 95% interval 0.820 to 0.880)
    """

    def __init__(self, levels: Any, estimate: Any, lower: Any, upper: Any, n: int):
        self.levels = np.atleast_1d(as_levels("levels", levels))
        k = len(self.levels)
        self.estimate, self.lower, self.upper = (
            _per_level(name, value, k)
            for name, value in (("estimate", estimate), ("lower", lower), ("upper", upper))
        )
        self.n = positive_int("n", n)

    def undercovered(self) -> FloatArray:
        """The levels whose interval lies wholly below them, shape (u,).

        Each interval is exact at its own level; over several levels some fall below
        by chance more often than at one.

        Returns
        -------
        ndarray, shape (u,)

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.ExpectedCoverageReport(
        ...     [0.68, 0.9], [0.7, 0.85], [0.66, 0.82], [0.74, 0.88], 500
        ... )
        >>> report.undercovered()
        array([0.9])
        """
        return self.levels[self.upper < self.levels]

    def plot(self, *, ax: Any = None) -> Any:
        """Draw the coverage against the nominal level: `fabulous.plot.expected_coverage`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Where to draw; a new axis by default.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> report = fab.ExpectedCoverageReport(
        ...     [0.68, 0.9], [0.7, 0.85], [0.66, 0.82], [0.74, 0.88], 500
        ... )
        >>> ax = report.plot()
        """
        return plotting.expected_coverage(self, ax=ax)

    def summary(self) -> str:
        """A one-line summary: the number of pairs and the levels below their interval.

        Returns
        -------
        str

        Examples
        --------
        >>> import fabulous as fab
        >>> fab.ExpectedCoverageReport([0.9], [0.91], [0.88], [0.93], 500).summary()
        '500 pairs; below nominal at 0 of 1 levels'
        """
        below = self.upper < self.levels
        found = "; ".join(
            f"{level:g} ({estimate:.3f}, 95% interval {lower:.3f} to {upper:.3f})"
            for level, estimate, lower, upper in zip(
                self.levels[below],
                self.estimate[below],
                self.lower[below],
                self.upper[below],
                strict=True,
            )
        )
        text = f"{self.n} pairs; below nominal at {int(below.sum())} of {len(self.levels)} levels"
        return f"{text}: {found}" if found else text

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.summary()})"


def coverage(
    sets_or_indicators: ConfidenceSets | Any,
    theta: Any,
    *,
    grid: Any = None,
    level: float | None = None,
    n_boot: int = 100,
    bins: int = 10,
    axes: Any = None,
    rng: np.random.Generator | int | None = None,
) -> CoverageReport:
    """Estimate the coverage C(θ) of any region method from held-out pairs (θᵢ, xᵢ).

    The indicators Zᵢ = 1{θᵢ ∈ R(xᵢ)} are those of fabulous sets, decided at θᵢ itself
    and never at the nearest grid point, or given by any method (credible regions,
    conformal sets). C(θ) = P(Z = 1 ∣ θ) is estimated by a gradient-boosted classifier of
    Z on θ, with bands from a nonparametric bootstrap of that fit: they show how much the
    fit moves with the data, and are not confidence bands for C(θ), since a smoothing
    learner is biased where C(θ) changes quickly. Beside them, binned Clopper–Pearson
    intervals on quantile cells of θ are exact for the average of C(θ) over each cell.

    With ``axes``, the fit and the cells use those columns of θ alone, and estimate
    C(θ_A) = P(Z = 1 ∣ θ_A), the coverage averaged over the other columns under the
    held-out pairs' distribution of θ: a view of p > 2 parameters in one or two
    dimensions, in which a local deficit along the averaged columns can be diluted. With
    indicators the fit equals that on ``theta[:, axes]``; with sets, membership is still
    decided at the full θᵢ; either way the report keeps ``axes`` to name its columns.

    Parameters
    ----------
    sets_or_indicators : ConfidenceSets or array_like of bool, shape (n,)
        Sets of the n held-out observations, or their indicators.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
        Where to report C(θ); by default at ``theta``, or its ``axes`` columns.
    level : float, optional
        The nominal level: required for indicators, and for sets of several levels, among
        their levels.
    n_boot : int, optional
        The number of bootstrap refits of the classifier.
    bins : int, optional
        The most cells of the binned estimate: ⌊bins^(1/d)⌋ per axis, cut at quantiles,
        with d the number of columns fitted.
    axes : sequence of int, optional
        Distinct columns of θ to estimate coverage over; all of them by default.
    rng : numpy.random.Generator, int or None, optional
        The source of the bootstrap draws, the classifier's seed, and the randomness of a
        randomized statistic.

    Returns
    -------
    CoverageReport

    Warns
    -----
    DataReuseWarning
        For sets from a calibrator, when rows of ``theta`` are among its calibration
        parameters, with their count: coverage on calibration data is optimistic.

    Notes
    -----
    Costs ``n_boot + 1`` classifier fits on n points.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(2000, 1))
    >>> covered = rng.uniform(size=2000) < 0.9
    >>> report = fab.coverage(covered, theta, grid=[[0.0]], level=0.9, n_boot=20, rng=1)
    >>> bool(abs(report.estimate[0] - 0.9) < 0.05)
    True
    """
    generator = as_rng(rng)
    theta_array = as_parameters("theta", theta)
    level = _as_level(level)
    n_boot, bins = positive_int("n_boot", n_boot), positive_int("bins", bins)
    columns = _columns(axes, theta_array.shape[1])
    fitted = theta_array[:, columns]
    points = _points(grid, fitted)
    indicators, level = _inside(sets_or_indicators, theta_array, level, generator)
    if isinstance(sets_or_indicators, ConfidenceSets):
        _warn_reuse(sets_or_indicators, theta_array)
    estimate, lower, upper = _bands(fitted, indicators, points, n_boot, generator, _probability)
    binned = _binned(fitted, indicators, bins)
    return CoverageReport(points, estimate, lower, upper, level, binned, axes=columns)


def expected_coverage(
    sets_or_indicators: ConfidenceSets | Any,
    theta: Any,
    *,
    levels: Any = None,
    rng: np.random.Generator | int | None = None,
) -> ExpectedCoverageReport:
    """Estimate the expected coverage of any region method at each of its nominal levels.

    The expected coverage at level 1 − α is E_θ[C(θ)] = P(θ ∈ R(X)), the coverage C(θ)
    averaged over the held-out pairs' distribution of θ: the expected coverage that
    Hermans et al. (arXiv:2110.06581, Definition 2.1) define for highest posterior
    density regions, for any region method. Its estimate is the fraction of the pairs
    whose region covers θᵢ, with a two-sided 95% Clopper–Pearson interval at each level.
    The indicators are those of fabulous sets, decided at θᵢ itself, or given by any
    method (credible regions, conformal sets) at each level. A method that passes this
    check can still under-cover at some θ: `coverage` estimates C(θ) itself.

    Parameters
    ----------
    sets_or_indicators : ConfidenceSets or array_like of bool, shape (n, L) or (n,)
        Sets of the n held-out observations, at all their levels, or the indicators
        1{θᵢ ∈ R(xᵢ)} at L levels; shape (n,) for one level.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    levels : float or array_like, shape (L,), optional
        The nominal levels of the indicators' columns, required with indicators; sets
        carry their own.
    rng : numpy.random.Generator, int or None, optional
        The randomness of a randomized statistic.

    Returns
    -------
    ExpectedCoverageReport

    Warns
    -----
    DataReuseWarning
        For sets from a calibrator, when rows of ``theta`` are among its calibration
        parameters, with their count.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> levels = np.array([0.5, 0.9])
    >>> covered = np.arange(1000)[:, None] < 1000 * levels  # 500 and 900 of 1,000
    >>> report = fab.expected_coverage(covered, np.zeros((1000, 1)), levels=levels)
    >>> report.estimate
    array([0.5, 0.9])
    """
    theta_array = as_parameters("theta", theta)
    n = len(theta_array)
    if isinstance(sets_or_indicators, ConfidenceSets):
        if levels is not None:
            raise ValueError("levels applies to indicators; sets carry their own levels")
        indicators = sets_or_indicators.contains(theta_array, rng=as_rng(rng))
        _warn_reuse(sets_or_indicators, theta_array)
        nominal = sets_or_indicators.levels
    else:
        if levels is None:
            raise ValueError("levels is required with indicators: their columns' nominal levels")
        nominal = np.atleast_1d(as_levels("levels", levels))
        indicators = _indicator_columns(sets_or_indicators, n, len(nominal))
    hits = indicators.sum(axis=0)
    lower, upper = _clopper_pearson(hits, n)
    return ExpectedCoverageReport(nominal, hits / n, lower, upper, n)


def coverage_exact(
    method: Callable[[Any], Any],
    simulator: Callable[..., Any],
    theta: Any,
    *,
    n_rep: int,
    level: float | None = None,
    rng: np.random.Generator | int | None = None,
) -> CoverageReport:
    """The empirical coverage of a region method at each θ, by simulation.

    At each θⱼ, ``n_rep`` observations xⱼᵣ ~ p(x ∣ θⱼ) are simulated and the fraction
    of regions R(xⱼᵣ) that contain θⱼ is reported with its two-sided 95%
    Clopper–Pearson interval. It is the reference against which estimates are checked.

    Parameters
    ----------
    method : callable
        ``method(x)`` for x of shape (N, *event_shape): `ConfidenceSets`, whose
        membership is decided at θ itself, or a function ``contains(theta)`` that returns
        bool of shape (N,).
    simulator : callable
        ``simulator(theta, rng=rng)``: one observation per row of theta, shape
        (N, *event_shape).
    theta : array_like, shape (k, p)
        Where to report coverage.
    n_rep : int
        The number of observations per θ.
    level : float, optional
        The nominal level: required for a membership function, and for sets of several
        levels, among their levels.
    rng : numpy.random.Generator, int or None, optional
        Passed to the simulator, and to the membership of a randomized statistic.

    Returns
    -------
    CoverageReport

    Notes
    -----
    Simulates and decides membership for k · n_rep observations in one call.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> def method(x):  # the interval x ± 1.645σ, of exact coverage 0.9
    ...     return lambda theta: np.abs(x - theta)[:, 0] <= 1.645 * model.sigma
    >>> report = fab.coverage_exact(
    ...     method, model.simulate, [[0.0], [2.0]], n_rep=4000, level=0.9, rng=0
    ... )
    >>> bool(np.all((report.lower < 0.9) & (0.9 < report.upper)))
    True
    """
    generator = as_rng(rng)
    points = as_parameters("theta", theta)
    n_rep, level = positive_int("n_rep", n_rep), _as_level(level)
    repeated = np.repeat(points, n_rep, axis=0)
    regions = method(simulator(repeated, rng=generator))
    if not isinstance(regions, ConfidenceSets):
        if not callable(regions):
            raise TypeError(
                "method(x) must return ConfidenceSets or a membership function "
                f"contains(theta), got {type(regions).__name__}"
            )
        regions = regions(repeated)
    else:
        _check_count(regions, len(repeated))
    inside, level = _inside(regions, repeated, level, generator)
    hits = inside.reshape(len(points), n_rep).sum(axis=1)
    lower, upper = _clopper_pearson(hits, np.full(len(points), n_rep))
    return CoverageReport(points, hits / n_rep, lower, upper, level)


def power(
    sets_or_volumes: ConfidenceSets | Any,
    theta: Any,
    *,
    grid: Any = None,
    level: float | None = None,
    n_boot: int = 100,
    axes: Any = None,
    rng: np.random.Generator | int | None = None,
) -> PowerReport:
    """Estimate the expected volume V(θ) of any region method's sets from held-out pairs.

    The volumes |R(xᵢ)| are those of fabulous sets (`ConfidenceSets.volume`) or given by
    any method. V(θ) = E[|R(X)| ∣ θ] is estimated by a gradient-boosted regression of the
    volumes on the true θᵢ, with bands from a nonparametric bootstrap of that fit, which
    show how much the fit moves with the data and are not confidence bands for V(θ).
    With ``axes``, the regression is on those columns of θ alone, as in `coverage`.

    Parameters
    ----------
    sets_or_volumes : ConfidenceSets or array_like of float, shape (n,)
        Sets of the n held-out observations, or their volumes.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
        Where to report V(θ); by default at ``theta``, or its ``axes`` columns.
    level : float, optional
        The nominal level: required for volumes, and for sets of several levels, among
        their levels.
    n_boot : int, optional
        The number of bootstrap refits of the regression.
    axes : sequence of int, optional
        Distinct columns of θ to estimate the volume over; all of them by default.
    rng : numpy.random.Generator, int or None, optional
        The source of the bootstrap draws and the regression's seed.

    Returns
    -------
    PowerReport

    Warns
    -----
    DataReuseWarning
        For sets from a calibrator, when rows of ``theta`` are among its calibration
        parameters, with their count.

    Notes
    -----
    Costs ``n_boot + 1`` regression fits on n points.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(2000, 1))
    >>> volumes = 2 + theta[:, 0] ** 2 + rng.normal(scale=0.1, size=2000)
    >>> report = fab.power(volumes, theta, grid=[[0.0]], level=0.9, n_boot=20, rng=1)
    >>> bool(abs(report.estimate[0] - 2.0) < 0.1)
    True
    """
    generator = as_rng(rng)
    theta_array = as_parameters("theta", theta)
    level, n_boot = _as_level(level), positive_int("n_boot", n_boot)
    columns = _columns(axes, theta_array.shape[1])
    fitted = theta_array[:, columns]
    points = _points(grid, fitted)
    if isinstance(sets_or_volumes, ConfidenceSets):
        sets = _single(sets_or_volumes, theta_array, level)
        volumes, level = sets.volume[:, 0], float(sets.levels[0])
        _warn_reuse(sets_or_volumes, theta_array)
    else:
        if level is None:
            raise ValueError("level is required with volumes: the regions' nominal level")
        volumes = _per_point("volumes", sets_or_volumes, len(theta_array))
        bad = np.flatnonzero(~(volumes >= 0) | ~np.isfinite(volumes))
        if bad.size:
            raise ValueError(
                f"volumes must be finite and nonnegative, got {volumes[bad[:5]].tolist()} at "
                f"rows {bad[:5].tolist()}"
            )
    estimate, lower, upper = _bands(fitted, volumes, points, n_boot, generator, _mean)
    return PowerReport(points, estimate, lower, upper, level, axes=columns)


def power_exact(
    method: Callable[[Any], ConfidenceSets],
    simulator: Callable[..., Any],
    theta: Any,
    *,
    n_rep: int,
    level: float | None = None,
    rng: np.random.Generator | int | None = None,
) -> PowerReport:
    """The expected volume of a method's sets at each θ, by simulation.

    At each θⱼ, ``n_rep`` observations xⱼᵣ ~ p(x ∣ θⱼ) are simulated, and the mean volume
    of the sets R(xⱼᵣ) is reported with its two-sided 95% Student t interval,
    mean ± t₀.₉₇₅,ₙ₋₁ s/√n for n = ``n_rep``.

    Parameters
    ----------
    method : callable
        ``method(x)`` for x of shape (N, *event_shape), returning `ConfidenceSets`.
    simulator : callable
        ``simulator(theta, rng=rng)``: one observation per row of theta, shape
        (N, *event_shape).
    theta : array_like, shape (k, p)
        Where to report the volume.
    n_rep : int
        The number of observations per θ, at least 2.
    level : float, optional
        The level, among the sets' levels; required for sets of several levels.
    rng : numpy.random.Generator, int or None, optional
        Passed to the simulator.

    Returns
    -------
    PowerReport

    Notes
    -----
    Simulates and builds sets for k · n_rep observations in one call.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> grid = fab.Grid.regular([-10, 10], 2001)
    >>> def method(x):  # the interval x ± 1.645σ, of length 3.29σ
    ...     mask = np.abs(grid.points[:, 0] - x) <= 1.645 * model.sigma
    ...     with warnings.catch_warnings():
    ...         warnings.simplefilter("ignore", fab.GridWarning)
    ...         return fab.ConfidenceSets(mask[:, None, :], grid, 0.9)
    >>> report = fab.power_exact(method, model.simulate, [[0.0]], n_rep=500, rng=0)
    >>> bool(abs(report.estimate[0] - 3.29 * model.sigma) < 0.01)
    True
    """
    generator = as_rng(rng)
    points = as_parameters("theta", theta)
    n_rep, level = positive_int("n_rep", n_rep), _as_level(level)
    if n_rep < 2:
        raise ValueError(f"n_rep must be at least 2 for an interval, got {n_rep}")
    sets = method(simulator(np.repeat(points, n_rep, axis=0), rng=generator))
    if not isinstance(sets, ConfidenceSets):
        raise TypeError(f"method(x) must return ConfidenceSets, got {type(sets).__name__}")
    repeated = np.repeat(points, n_rep, axis=0)
    _check_count(sets, len(repeated))
    sets = _single(sets, repeated, level)
    volumes = sets.volume[:, 0].reshape(len(points), n_rep)
    mean, error = volumes.mean(axis=1), stats.sem(volumes, axis=1)
    # volumes equal over the replicates have no Monte Carlo error: the interval is the mean
    spread = error > 0
    lower, upper = mean.copy(), mean.copy()
    lower[spread], upper[spread] = stats.t.interval(
        _BAND, n_rep - 1, loc=mean[spread], scale=error[spread]
    )
    return PowerReport(points, mean, lower, upper, float(sets.levels[0]))


def hpd_indicators(posterior: Any, theta: Any, x: Any, grid: Any, level: float) -> BoolArray:
    """Whether θᵢ is in the highest-posterior-density region of xᵢ at a level, shape (n,).

    The region is the smallest set of grid points, by density, whose posterior mass
    reaches the level: {θ : π̂(θ ∣ x) ≥ π̂(θ_(j) ∣ x)}, with the points ordered by
    decreasing density and j the first at which their cumulative mass is at least the
    level, the mass of a point being its normalized density times its weight (the grid's
    weights, or equal for an unweighted grid). θᵢ is judged by its own density, not that
    of its nearest grid point. Credible regions carry no frequentist guarantee; these
    indicators let `coverage` say where they fail.

    Parameters
    ----------
    posterior : PosteriorModel or adaptable model
        Anything `fab.as_posterior` accepts.
    theta : array_like, shape (n, p)
        The true parameters.
    x : array_like, shape (n, *event_shape)
    grid : Grid or array_like, shape (m, p)
        Points that cover the posterior's mass; equally spaced or weighted by cell volume.
    level : float
        The credible level, in (0, 1).

    Returns
    -------
    ndarray of bool, shape (n,)

    Notes
    -----
    Costs n · (m + 1) posterior density evaluations.

    Examples
    --------
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> grid = fab.Grid.regular([-6, 6], 601)
    >>> fab.hpd_indicators(model.posterior, [[0.5], [3.0]], [[0.0], [0.0]], grid, 0.9)
    array([ True, False])
    """
    statistic = LogPosterior(posterior)
    grid = _as_grid("grid", grid)
    level = float(as_levels("level", level))
    theta_array = as_parameters("theta", theta, dim=grid.dim)
    log_density = -statistic.grid(grid, x)  # (n, m)
    check_paired(theta_array, log_density)
    log_mass = log_density
    if grid.weights is not None:
        with np.errstate(divide="ignore"):
            log_mass = log_density + np.log(grid.weights)
    total = special.logsumexp(log_mass, axis=1, keepdims=True)
    if not np.isfinite(total).all():
        rows = np.flatnonzero(~np.isfinite(total[:, 0]))
        raise ValueError(
            f"the posterior has no finite, positive mass on the grid for observations "
            f"{rows[:5].tolist()}; a grid that covers its support is needed"
        )
    mass = np.exp(log_mass - total)
    # θ is in the HPD region when the grid mass of strictly higher density is below the
    # level: no sort is needed
    density = -statistic.paired(theta_array, x)
    above = np.where(log_density > density[:, None], mass, 0.0).sum(axis=1)
    return above < level


def _as_level(level: Any) -> float | None:
    if level is None:
        return None
    levels = as_levels("level", level)
    if levels.ndim:
        raise ValueError(f"level must be one number in (0, 1), got {level!r}")
    return float(levels)


def _columns(axes: Any, p: int) -> tuple[int, ...]:
    # the columns of θ to fit on: all, or distinct integers in [0, p)
    if axes is None:
        return tuple(range(p))
    array = np.asarray(axes)
    if array.ndim != 1 or array.size == 0 or not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"axes must be a nonempty sequence of integers, got {axes!r}")
    if len(np.unique(array)) != len(array) or not ((array >= 0) & (array < p)).all():
        raise ValueError(f"axes must be distinct columns of theta, in [0, {p}), got {axes!r}")
    return tuple(int(j) for j in array)


def _report_axes(axes: Any, p: int) -> tuple[int, ...]:
    # a report's axes: one distinct nonnegative column of the parameter per column of θ
    if axes is None:
        return tuple(range(p))
    array = np.asarray(axes)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"axes must be a sequence of integers, got {axes!r}")
    if len(array) != p or len(np.unique(array)) != p or (array < 0).any():
        raise ValueError(
            f"axes must be {p} distinct nonnegative columns, one per column of theta, got {axes!r}"
        )
    return tuple(int(j) for j in array)


def _per_point(name: str, value: Any, k: int) -> FloatArray:
    array = as_float64(name, value)
    if array.shape != (k,):
        raise ValueError(f"{name} must have shape ({k},), one value per θ, got {array.shape}")
    return array


def _inside(
    regions: Any, theta: FloatArray, level: float | None, rng: np.random.Generator
) -> tuple[BoolArray, float]:
    # the indicators 1{θᵢ ∈ R(xᵢ)} and their nominal level: of sets, decided at θᵢ itself
    # at one of their levels; otherwise given, with the level required
    if not isinstance(regions, ConfidenceSets):
        if level is None:
            raise ValueError("level is required with indicators: the regions' nominal level")
        return _indicators(regions, len(theta)), level
    sets = _single(regions, theta, level)
    return sets.contains(theta, rng=rng)[:, 0], float(sets.levels[0])


def _per_level(name: str, value: Any, k: int) -> FloatArray:
    array = as_float64(name, value)
    if array.shape != (k,):
        raise ValueError(f"{name} must have shape ({k},), one value per level, got {array.shape}")
    return array


def _indicator_columns(value: Any, n: int, k: int) -> BoolArray:
    # indicators at k levels, (n, k); (n,) is one level
    array = np.asarray(value)
    if array.ndim == 1 and k == 1:
        array = array[:, None]
    if array.dtype != bool or array.shape != (n, k):
        raise ValueError(
            f"indicators must be bool of shape ({n}, {k}), one row per pair and one column "
            f"per level, got dtype {array.dtype} and shape {array.shape}"
        )
    return array


def _check_count(sets: ConfidenceSets, n: int) -> None:
    if len(sets) != n:
        raise ValueError(f"method(x) must return one set per observation, {n}, got {len(sets)}")


def _single(sets: ConfidenceSets, theta: FloatArray, level: float | None) -> ConfidenceSets:
    # the sets at the level of that value, or at their only one, after checking that θ
    # has one row per set and the sets' dimension
    as_parameters("theta", theta, dim=sets.grid.dim)
    if len(sets) != len(theta):
        raise ValueError(f"theta must have one row per set, {len(sets)}, got {len(theta)}")
    return sets._one_level(level)


def _points(grid: Any, theta: FloatArray) -> FloatArray:
    # where to report: the grid's points, one column per fitted axis, or θ itself
    if grid is None:
        return theta
    points = _as_grid("grid", grid).points
    if points.ndim == 2 and points.shape[1] != theta.shape[1]:
        raise ValueError(
            f"grid must have shape (n, {theta.shape[1]}), one column per column of theta "
            f"fitted (all, or those of axes), got shape {points.shape}"
        )
    return as_parameters("grid", points)


def _indicators(value: Any, n: int) -> BoolArray:
    array = np.asarray(value)
    if array.dtype != bool or array.shape != (n,):
        raise ValueError(
            f"indicators must be bool of shape ({n},), one per pair, got dtype {array.dtype} "
            f"and shape {array.shape}"
        )
    return array


def _warn_reuse(sets: ConfidenceSets, theta: FloatArray) -> None:
    if sets._membership is not None:
        warn_reuse(sets._membership.shared(theta), len(theta))


def _bands(
    theta: FloatArray,
    values: Any,
    points: FloatArray,
    n_boot: int,
    rng: np.random.Generator,
    smooth: Callable[..., tuple[FloatArray, int | None]],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    # the smoothed estimate at the points and its central bootstrap band; each refit runs
    # the estimate's boosting iterations, since a resample's held-out rows would repeat
    # its training rows and early stopping would regularize the refits unlike the estimate
    estimate, iterations = smooth(theta, values, points, rng, None)
    draws = rng.integers(len(theta), size=(n_boot, len(theta)))
    boot = np.array([smooth(theta[i], values[i], points, rng, iterations)[0] for i in draws])
    lower, upper = np.quantile(boot, [(1 - _BAND) / 2, (1 + _BAND) / 2], axis=0)
    return estimate, lower, upper


def _probability(
    theta: FloatArray,
    indicators: BoolArray,
    points: FloatArray,
    rng: np.random.Generator,
    iterations: int | None,
) -> tuple[FloatArray, int | None]:
    # P(Z = 1 | θ) at the points and the iterations the fit used; indicators of one class
    # have their fraction everywhere, and the stratified held-out tenth of early stopping
    # needs two of each class
    n, covered = len(indicators), int(indicators.sum())
    if covered in (0, n):
        return np.full(len(points), float(indicators[0])), iterations
    options = _options(n, rng, iterations, stoppable=min(covered, n - covered) >= 2)
    model = HistGradientBoostingClassifier(**options).fit(theta, indicators)
    return np.asarray(model.predict_proba(points)[:, 1], np.float64), int(model.n_iter_)


def _mean(
    theta: FloatArray,
    volumes: FloatArray,
    points: FloatArray,
    rng: np.random.Generator,
    iterations: int | None,
) -> tuple[FloatArray, int | None]:
    # E[|R(X)| | θ] at the points, by squared error, and the iterations the fit used
    model = HistGradientBoostingRegressor(**_options(len(volumes), rng, iterations))
    model.fit(theta, volumes)
    return np.asarray(model.predict(points), np.float64), int(model.n_iter_)


def _options(
    n: int, rng: np.random.Generator, iterations: int | None, stoppable: bool = True
) -> dict[str, Any]:
    # the §7.6 setting, seeded: `iterations` fixed, or found by early stopping on a held-out
    # tenth when it has two rows and the caller's sample allows it
    options: dict[str, Any] = {**_BOOSTING, "random_state": int(rng.integers(2**32))}
    if iterations is not None:
        options.update(early_stopping=False, max_iter=iterations)
    elif not stoppable or np.ceil(_BOOSTING["validation_fraction"] * n) < 2:
        options["early_stopping"] = False
    return options


def _binned(theta: FloatArray, indicators: BoolArray, bins: int) -> CoverageBins:
    # cells cut at quantiles of each axis, at most `bins` of them, the fraction covered in
    # each, and its Clopper–Pearson interval
    per_axis = int(np.floor(bins ** (1 / theta.shape[1]) + 1e-9))
    quantiles = np.arange(1, per_axis) / per_axis
    edges = tuple(np.quantile(column, quantiles) for column in theta.T)
    pairs = zip(edges, theta.T, strict=True)
    index = tuple(np.searchsorted(e, c, side="right") for e, c in pairs)
    cell = np.ravel_multi_index(index, (per_axis,) * theta.shape[1])
    cells = per_axis ** theta.shape[1]
    count = np.bincount(cell, minlength=cells)
    hits = np.bincount(cell, weights=indicators, minlength=cells)
    lower, upper = _clopper_pearson(hits, count)
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = hits / count
    return CoverageBins(edges, count.astype(np.int64), estimate, lower, upper)


def _clopper_pearson(hits: Any, count: Any) -> tuple[FloatArray, FloatArray]:
    # the two-sided exact interval for a binomial proportion; NaN where count is 0
    hits, count = np.asarray(hits, np.float64), np.asarray(count, np.float64)
    tail = (1 - _BAND) / 2
    with np.errstate(invalid="ignore"):
        lower = np.where(hits > 0, stats.beta.ppf(tail, hits, count - hits + 1), 0.0)
        upper = np.where(hits < count, stats.beta.ppf(1 - tail, hits + 1, count - hits), 1.0)
    empty = count == 0
    return np.where(empty, np.nan, lower), np.where(empty, np.nan, upper)
