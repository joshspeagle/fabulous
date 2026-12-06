"""Coverage diagnostics of any region method (spec §10)."""

import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special, stats
from sklearn.ensemble import HistGradientBoostingClassifier

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_levels,
    as_parameters,
    as_rng,
    check_paired,
    positive_int,
    row_hashes,
    user_stacklevel,
)
from fabulous.calibration._methods import _BOOSTING
from fabulous.grid import _as_grid
from fabulous.results import ConfidenceSets
from fabulous.statistics import LogPosterior
from fabulous.warnings import DataReuseWarning

__all__ = ["CoverageBins", "CoverageReport", "coverage", "coverage_exact", "hpd_indicators"]

# The confidence of the Clopper–Pearson intervals and the central probability of the
# bootstrap bands: two-sided 95%, the convention of a report read by eye (S11)
_BAND = 0.95
_MINORITY = 20


class CoverageBins(NamedTuple):
    """The binned estimate of coverage: a partition of θ into cells of equal counts.

    Attributes
    ----------
    edges : tuple of ndarray
        The inner cell edges along each axis, quantiles of the diagnostic θ.
    size : ndarray of int, shape (c,)
        The number of indicators in each cell, in C order over the axes' cells.
    estimate, lower, upper : ndarray, shape (c,)
        The fraction covered and its two-sided 95% Clopper–Pearson interval, an exact
        statement about the average of C(θ) over the cell; NaN for an empty cell.
    """

    edges: tuple[FloatArray, ...]
    size: npt.NDArray[np.int64]
    estimate: FloatArray
    lower: FloatArray
    upper: FloatArray


class CoverageReport:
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

    Attributes
    ----------
    theta : ndarray, shape (k, p)
    estimate, lower, upper : ndarray, shape (k,)
    level : float
    bins : CoverageBins or None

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
    ):
        self.theta = as_parameters("theta", theta)
        k = len(self.theta)
        self.estimate, self.lower, self.upper = (
            _per_point(name, value, k)
            for name, value in (("estimate", estimate), ("lower", lower), ("upper", upper))
        )
        self.level = float(as_levels("level", level))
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
        return self.theta[self.upper < self.level - tol]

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
        under = int((self.upper < self.level).sum())
        return (
            f"nominal {self.level:.3f}, mean {self.estimate.mean():.3f}, minimum "
            f"{minimum:.3f} at θ = {np.array2string(theta, precision=3)}, under-covering "
            f"{under} of {len(self.theta)} ({under / len(self.theta):.1%})"
        )

    def __repr__(self) -> str:
        return f"CoverageReport({self.summary()})"


def coverage(
    sets_or_indicators: ConfidenceSets | Any,
    theta: Any,
    *,
    grid: Any = None,
    level: float | None = None,
    n_boot: int = 100,
    bins: int = 10,
    rng: np.random.Generator | int | None = None,
) -> CoverageReport:
    """Estimate the coverage C(θ) of any region method from held-out pairs (θᵢ, xᵢ).

    The indicators Zᵢ = 1{θᵢ ∈ R(xᵢ)} are those of fabulous sets, decided at θᵢ itself
    and never at the nearest grid point, or given by any method (credible regions,
    conformal sets). C(θ) = P(Z = 1 ∣ θ) is estimated by a gradient-boosted classifier of
    Z on θ, with bands from a nonparametric bootstrap of that fit: they show how much the
    fit moves with the data, and are not confidence bands for C(θ), since a smoothing
    learner is biased where C(θ) changes quickly. Beside them, binned Clopper–Pearson
    intervals on cells of equal counts are exact for the average of C(θ) over each cell.

    Parameters
    ----------
    sets_or_indicators : ConfidenceSets or array_like of bool, shape (n,)
        Sets of the n held-out observations, or their indicators.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    grid : Grid or array_like, shape (k, p), optional
        Where to report C(θ); by default at ``theta``.
    level : float, optional
        The nominal level: required for indicators, and for sets of several levels, among
        their levels.
    n_boot : int, optional
        The number of bootstrap refits of the classifier.
    bins : int, optional
        The number of cells of the binned estimate, ⌈bins^(1/p)⌉ per axis.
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
    if isinstance(sets_or_indicators, ConfidenceSets):
        sets = sets_or_indicators
        column = _level_column(sets.levels, level)
        indicators = sets.contains(theta_array, rng=generator)[:, column]
        level = float(sets.levels[column])
        _warn_reuse(sets, theta_array)
    else:
        if level is None:
            raise ValueError("level is required with indicators: the regions' nominal level")
        indicators = _indicators(sets_or_indicators, len(theta_array))
    points = theta_array if grid is None else _as_grid("grid", grid).points
    if points.shape[1] != theta_array.shape[1]:
        raise ValueError(
            f"grid must have dimension {theta_array.shape[1]}, as theta, got {points.shape[1]}"
        )
    n_boot = positive_int("n_boot", n_boot)
    estimate = _classify(theta_array, indicators, points, generator)
    draws = generator.integers(len(theta_array), size=(n_boot, len(theta_array)))
    boot = np.array([_classify(theta_array[i], indicators[i], points, generator) for i in draws])
    lower, upper = np.quantile(boot, [(1 - _BAND) / 2, (1 + _BAND) / 2], axis=0)
    binned = _binned(theta_array, indicators, positive_int("bins", bins))
    return CoverageReport(points, estimate, lower, upper, level, binned)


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
    n_rep = positive_int("n_rep", n_rep)
    repeated = np.repeat(points, n_rep, axis=0)
    regions = method(simulator(repeated, rng=generator))
    if isinstance(regions, ConfidenceSets):
        column = _level_column(regions.levels, level)
        inside = regions.contains(repeated, rng=generator)[:, column]
        level = float(regions.levels[column])
    elif callable(regions):
        if level is None:
            raise ValueError("level is required with a membership function: its nominal level")
        inside = _indicators(regions(repeated), len(repeated))
    else:
        raise TypeError(
            "method(x) must return ConfidenceSets or a membership function contains(theta), "
            f"got {type(regions).__name__}"
        )
    hits = inside.reshape(len(points), n_rep).sum(axis=1)
    lower, upper = _clopper_pearson(hits, np.full(len(points), n_rep))
    return CoverageReport(points, hits / n_rep, lower, upper, level)


def hpd_indicators(posterior: Any, x: Any, theta: Any, grid: Any, level: float) -> BoolArray:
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
    x : array_like, shape (n, *event_shape)
    theta : array_like, shape (n, p)
        The true parameters.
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
    >>> fab.hpd_indicators(model.posterior, [[0.0], [0.0]], [[0.5], [3.0]], grid, 0.9)
    array([ True, False])
    """
    statistic = LogPosterior(posterior)
    grid = _as_grid("grid", grid)
    level = float(as_levels("level", level))
    theta_array = as_parameters("theta", theta, dim=grid.dim)
    log_density = -statistic.grid(x, grid)  # (n, m)
    check_paired(theta_array, log_density)
    weights = np.full(len(grid), 1 / len(grid)) if grid.weights is None else grid.weights
    with np.errstate(divide="ignore"):
        log_mass = log_density + np.log(weights)
    order = np.argsort(-log_density, axis=1, kind="stable")
    mass = np.exp(log_mass - special.logsumexp(log_mass, axis=1, keepdims=True))
    cumulative = np.cumsum(np.take_along_axis(mass, order, axis=1), axis=1)
    # the first point, in decreasing density, at which the cumulative mass reaches the level
    last = np.minimum((cumulative < level).sum(axis=1), len(grid) - 1)
    edge = order[np.arange(len(order)), last]
    threshold = log_density[np.arange(len(order)), edge]
    return np.asarray(-statistic.paired(x, theta_array) >= threshold)


def _per_point(name: str, value: Any, k: int) -> FloatArray:
    array = np.array(value, dtype=np.float64)
    if array.shape != (k,):
        raise ValueError(f"{name} must have shape ({k},), one value per θ, got {array.shape}")
    return array


def _level_column(levels: FloatArray, level: float | None) -> int:
    if level is None:
        if len(levels) > 1:
            raise ValueError(
                f"level is required for sets of several levels, one of {levels.tolist()}"
            )
        return 0
    matches = np.flatnonzero(np.isclose(levels, level, rtol=0, atol=1e-12))
    if not len(matches):
        raise ValueError(f"level must be one of the sets' levels {levels.tolist()}, got {level}")
    return int(matches[0])


def _indicators(value: Any, n: int) -> BoolArray:
    array = np.asarray(value)
    if array.dtype != bool or array.shape != (n,):
        raise ValueError(
            f"indicators must be bool of shape ({n},), one per pair, got dtype {array.dtype} "
            f"and shape {array.shape}"
        )
    return array


def _warn_reuse(sets: ConfidenceSets, theta: FloatArray) -> None:
    calibrator = getattr(sets._membership, "calibrator", None)
    hashes = getattr(calibrator, "_hashes", None)
    if hashes is None:
        return
    shared = int(np.isin(row_hashes(theta), hashes).sum())
    if shared:
        warnings.warn(
            f"{shared} of {len(theta)} diagnostic parameter values are among the "
            "calibration parameters, so the coverage is optimistic there; diagnose on "
            "pairs simulated apart from the calibration set",
            DataReuseWarning,
            stacklevel=user_stacklevel(),
        )


def _classify(
    theta: FloatArray, indicators: BoolArray, points: FloatArray, rng: np.random.Generator
) -> FloatArray:
    # P(Z = 1 | θ) at the points. The classifier's early stopping holds out a stratified
    # tenth, which needs two of each class; below 20 of the rarer class the overall
    # fraction is the estimate everywhere, as the data cannot resolve more
    if min(indicators.sum(), (~indicators).sum()) < _MINORITY:
        return np.full(len(points), float(indicators.mean()))
    seed = int(rng.integers(2**32))
    model = HistGradientBoostingClassifier(**_BOOSTING, random_state=seed)
    return np.asarray(model.fit(theta, indicators).predict_proba(points)[:, 1], np.float64)


def _binned(theta: FloatArray, indicators: BoolArray, bins: int) -> CoverageBins:
    # cells of equal counts along each axis, the fraction covered in each, and its
    # Clopper–Pearson interval
    per_axis = int(np.ceil(bins ** (1 / theta.shape[1]) - 1e-9))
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
