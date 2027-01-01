from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import stats

from fabulous._arrays import (
    FloatArray,
    as_rng,
    column_names,
    positive_int,
    symbols,
)
from fabulous._sampled import SampledSets
from fabulous._warnings import silenced
from fabulous.calibration import Calibrator
from fabulous.calibration._inputs import check_interest, check_theta_dim
from fabulous.diagnostics._regions import (
    _BAND,
    Sets,
    _as_level,
    _clopper_pearson,
    _inside,
    _parameter_names,
    _single,
    _volumes,
)
from fabulous.diagnostics._reports import CoverageReport, PowerReport
from fabulous.grid import Grid, _as_grid
from fabulous.results import ConfidenceSets
from fabulous.warnings import DataReuseWarning


def coverage_exact(
    method: Callable[[Any], Any] | Calibrator,
    simulator: Callable[..., Any],
    theta: Any,
    *,
    n_rep: int,
    level: float | None = None,
    theta_dim: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> CoverageReport:
    """The empirical coverage of a region method at each θ, by simulation.

    At each θⱼ, ``n_rep`` observations xⱼᵣ ~ p(x ∣ θⱼ) are simulated and the fraction
    of regions R(xⱼᵣ) that contain θⱼ is reported with its two-sided 95%
    Clopper–Pearson interval. It is the reference against which estimates are checked.

    With nuisance parameters ν, the points are pairs (θⱼ, νⱼ): the observations are simulated
    at both, and a region R(xⱼᵣ) of θ covers when it contains θⱼ. The coverage guaranteed at θ
    is the least over all ν, and the report holds the ν it is given alone.

    Parameters
    ----------
    method : callable or Calibrator
        ``method(x)`` for x of shape (N, *event_shape): `ConfidenceSets` or `SampledSets`,
        whose membership is decided at θ itself, or a function ``contains(theta)`` that
        returns bool of shape (N,), for theta of shape (N, p). A fitted `Calibrator` stands for its
        `Calibrator.contains`, which needs no grid.
    simulator : callable
        ``simulator(theta, rng=rng)``: one observation per row of theta, with its nuisance
        columns, shape (N, *event_shape).
    theta : Grid or array_like, shape (k, p) or (k, p + q)
        Where to report coverage: values of θ, each followed by those of the nuisance
        parameters if there are any. The report takes the names of a `Grid`; without one,
        the calibration's or those of the sets. With nuisances, a data frame names the
        columns that these leave without a name.
    n_rep : int
        The number of observations per point.
    level : float, optional
        The nominal level, one number: required for a membership function; for sets of
        several levels, among their levels; and for a `Calibrator`, as in
        `Calibrator.contains`, which takes a sequence too.
    theta_dim : int, optional
        The number p of parameters of interest, the first columns of ``theta``, as in
        `Calibrator.fit`. By default every column, or for a `Calibrator` whose calibration
        had the columns of ``theta``, its own p.
    rng : numpy.random.Generator, int or None, optional
        Passed to the simulator, and to the membership of a randomized statistic.

    Returns
    -------
    CoverageReport
        Its ``theta`` holds the points with their nuisance columns, which are named ν where
        neither ``theta`` nor the calibration names them.

    Warns
    -----
    GridWarning
        For a pair such as ``(-3, 3)`` as ``theta``, which is read as two values of θ.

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

    With a nuisance ν, here the scale of the noise, the same interval covers less where ν is
    larger than the σ it was built for:

    >>> def simulate(parameters, rng):  # columns θ and ν
    ...     return rng.normal(parameters[:, :1], parameters[:, 1:])
    >>> points = [[0.0, model.sigma], [0.0, 2 * model.sigma]]
    >>> report = fab.coverage_exact(
    ...     method, simulate, points, n_rep=4000, level=0.9, theta_dim=1, rng=0
    ... )
    >>> report.estimate.round(2)
    array([0.9 , 0.58])
    >>> print(report.summary())  # doctest: +ELLIPSIS
    nominal 0.900, ... at (θ, ν) = [0. 2.], ...; test of coverage ≥ nominal at each θ: p < 0.0001
    """
    generator = as_rng("rng", rng)
    where = _as_points(theta)
    n_rep, level = positive_int("n_rep", n_rep), _as_level(level)
    if isinstance(method, Calibrator):
        # before the simulations, which may take long
        level = float(method._check_membership(level, "coverage_exact")[1])
        inputs = method._fitted.inputs
        p, known = inputs.dim, inputs.check_points(theta, where.dim, theta_dim)
        method = _membership(method, level, generator)
    else:
        p, known = _split(where, theta_dim), None
    repeated, regions = _replicates(method, simulator, theta, where.points, p, n_rep, generator)
    if not isinstance(regions, Sets):
        if not callable(regions):
            raise TypeError(
                "method(x) must return ConfidenceSets, SampledSets or a membership function "
                f"contains(theta), got {type(regions).__name__}"
            )
        regions = regions(repeated)
    inside, level = _inside(regions, repeated, level, generator)
    hits = inside.reshape(len(where), n_rep).sum(axis=1)
    lower, upper = _clopper_pearson(hits, np.full(len(where), n_rep))
    names = _names(where, p, known or _parameter_names(regions), column_names(theta))
    report = CoverageReport(where.points, hits / n_rep, lower, upper, level, names=names)
    report._intervals = True
    report._counts = np.full(len(where), n_rep), hits
    return report


def power_exact(
    method: Callable[[Any], ConfidenceSets | SampledSets],
    simulator: Callable[..., Any],
    theta: Any,
    *,
    n_rep: int,
    level: float | None = None,
    theta_dim: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> PowerReport:
    """The expected volume of a method's sets at each θ, by simulation.

    At each θⱼ, ``n_rep`` observations xⱼᵣ ~ p(x ∣ θⱼ) are simulated, and the mean volume
    of the sets R(xⱼᵣ) is reported with its two-sided 95% Student t interval,
    mean ± t₀.₉₇₅,ₙ₋₁ s/√n for n = ``n_rep``.

    Parameters
    ----------
    method : callable
        ``method(x)`` for x of shape (N, *event_shape), returning `ConfidenceSets` or
        `SampledSets`. For a `Calibrator`, ``lambda x: calibrator.confidence_sets(grid, x)``,
        or ``calibrator.sample_sets`` itself, which needs no grid and must find every set.
    simulator : callable
        ``simulator(theta, rng=rng)``: one observation per row of theta, with its nuisance
        columns, shape (N, *event_shape).
    theta : Grid or array_like, shape (k, p) or (k, p + q)
        Where to report the volume: values of θ, each followed by those of the nuisance
        parameters if there are any. The report takes the names of a `Grid`; without one,
        those of the sets. With nuisances, a data frame names the columns that these leave
        without a name.
    n_rep : int
        The number of observations per point, at least 2.
    level : float, optional
        The level, one number among the sets' levels; required for sets of several levels.
    theta_dim : int, optional
        The number p of parameters of interest, the first columns of ``theta`` and the
        dimension of the sets; every column by default.
    rng : numpy.random.Generator, int or None, optional
        Passed to the simulator.

    Returns
    -------
    PowerReport
        Its ``theta`` holds the points with their nuisance columns, as in `coverage_exact`.

    Warns
    -----
    GridWarning
        For a pair as ``theta``, as in `coverage_exact`.

    Notes
    -----
    Simulates and builds sets for k · n_rep observations in one call.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> grid = fab.Grid.regular([-10, 10], 2001)
    >>> def method(x):  # the interval x ± 1.645σ, of length 3.29σ
    ...     mask = np.abs(grid.points[:, 0] - x) <= 1.645 * model.sigma
    ...     return fab.ConfidenceSets(mask[:, None, :], grid, 0.9)
    >>> report = fab.power_exact(method, model.simulate, [[0.0]], n_rep=500, rng=0)
    >>> bool(abs(report.estimate[0] - 3.29 * model.sigma) < 0.01)
    True
    """
    if isinstance(method, Calibrator):
        raise TypeError(
            "a Calibrator alone gives no volumes; pass lambda x: "
            "calibrator.confidence_sets(grid, x, level), or calibrator.sample_sets, as the method"
        )
    generator = as_rng("rng", rng)
    where = _as_points(theta)
    n_rep, level = positive_int("n_rep", n_rep), _as_level(level)
    if n_rep < 2:
        raise ValueError(f"n_rep must be at least 2 for an interval, got {n_rep}")
    p = _split(where, theta_dim)
    repeated, sets = _replicates(method, simulator, theta, where.points, p, n_rep, generator)
    if not isinstance(sets, Sets):
        raise TypeError(
            f"method(x) must return ConfidenceSets or SampledSets, got {type(sets).__name__}"
        )
    sets = _single(sets, repeated, level)
    volumes = _volumes(sets).reshape(len(where), n_rep)
    mean, error = volumes.mean(axis=1), stats.sem(volumes, axis=1)
    # volumes equal over the replicates have no Monte Carlo error: the interval is the mean
    spread = error > 0
    lower, upper = mean.copy(), mean.copy()
    lower[spread], upper[spread] = stats.t.interval(
        _BAND, n_rep - 1, loc=mean[spread], scale=error[spread]
    )
    # no volume is negative, though the interval of a few unequal ones can reach below 0
    lower = np.maximum(lower, 0.0)
    names = _names(where, p, sets._names(), column_names(theta))
    report = PowerReport(where.points, mean, lower, upper, float(sets.levels[0]), names=names)
    report._intervals = True
    return report


def _as_points(theta: Any) -> Grid:
    # without the names of a data frame, which a report of `coverage` leaves out too
    return theta if isinstance(theta, Grid) else Grid(_as_grid("theta", theta).points)


def _split(where: Grid, theta_dim: Any) -> int:
    return where.dim if theta_dim is None else check_theta_dim(theta_dim, where.dim)


def _membership(
    calibrator: Calibrator, level: float, rng: np.random.Generator
) -> Callable[[Any], Any]:
    # a calibrator as a method that gives membership functions
    def contains(theta: FloatArray, x: Any) -> Any:
        # each x is simulated here, so a θ of the calibration reuses none of its pairs
        with silenced(DataReuseWarning):
            return calibrator.contains(theta, x, level, rng=rng)

    return lambda x: lambda theta: contains(theta, x)


def _names(
    where: Grid, p: int, known: tuple[str, ...] | None, given: tuple[str, ...] | None
) -> tuple[str, ...] | None:
    # the names of the points' columns: their own, or else those known from the calibration or
    # the sets. With nuisances the others have those given by a data frame, or the symbols θ and ν
    if where.names is not None:
        return where.names
    q = where.dim - p
    if given is not None and len(set(given)) < len(given):
        given = None
    unnamed = given or (*symbols("θ", p), *symbols("ν", q))
    if known is not None:
        names = (*known, *unnamed[len(known) :])
        if len(set(names)) == len(names):
            return names
    return unnamed if q else None


def _replicates(
    method: Callable[[Any], Any],
    simulator: Callable[..., Any],
    theta: Any,
    points: FloatArray,
    p: int,
    n_rep: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, Any]:
    # the parameters of interest of each point n_rep times, and the method's regions of one
    # observation simulated at each repeated point
    parameters = np.repeat(points, n_rep, axis=0)
    regions = method(simulator(parameters, rng=rng))
    if isinstance(regions, Sets):
        if len(regions) != len(parameters):
            raise ValueError(
                f"method(x) must return one set per observation, {len(parameters)}, "
                f"got {len(regions)}"
            )
        check_interest("the sets have", regions._dim, points.shape[1], p)
        _check_order(theta, regions._names())
    return parameters[:, :p], regions


def _check_order(theta: Any, names: tuple[str, ...] | None) -> None:
    # that no name of the sets is that of another column of the points
    given = theta.names if isinstance(theta, Grid) else column_names(theta)
    if given and names and any(a != b and a in given for a, b in zip(names, given, strict=False)):
        raise ValueError(
            f"theta has the names {list(given)}, but the sets have {list(names)}; pass "
            "the columns of theta in the order of the sets"
        )
