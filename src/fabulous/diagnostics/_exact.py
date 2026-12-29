from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import stats

from fabulous._arrays import FloatArray, as_parameters, as_rng, positive_int
from fabulous.diagnostics._regions import (
    _BAND,
    _as_level,
    _clopper_pearson,
    _inside,
    _parameter_names,
    _single,
)
from fabulous.diagnostics._reports import CoverageReport, PowerReport
from fabulous.results import ConfidenceSets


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
    generator = as_rng("rng", rng)
    points = as_parameters("theta", theta)
    n_rep, level = positive_int("n_rep", n_rep), _as_level(level)
    repeated, regions = _replicates(method, simulator, points, n_rep, generator)
    if not isinstance(regions, ConfidenceSets):
        if not callable(regions):
            raise TypeError(
                "method(x) must return ConfidenceSets or a membership function "
                f"contains(theta), got {type(regions).__name__}"
            )
        regions = regions(repeated)
    inside, level = _inside(regions, repeated, level, generator)
    hits = inside.reshape(len(points), n_rep).sum(axis=1)
    lower, upper = _clopper_pearson(hits, np.full(len(points), n_rep))
    names = _parameter_names(regions)
    return CoverageReport(points, hits / n_rep, lower, upper, level, names=names)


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
    generator = as_rng("rng", rng)
    points = as_parameters("theta", theta)
    n_rep, level = positive_int("n_rep", n_rep), _as_level(level)
    if n_rep < 2:
        raise ValueError(f"n_rep must be at least 2 for an interval, got {n_rep}")
    repeated, sets = _replicates(method, simulator, points, n_rep, generator)
    if not isinstance(sets, ConfidenceSets):
        raise TypeError(f"method(x) must return ConfidenceSets, got {type(sets).__name__}")
    sets = _single(sets, repeated, level)
    volumes = sets.volume[:, 0].reshape(len(points), n_rep)
    mean, error = volumes.mean(axis=1), stats.sem(volumes, axis=1)
    # volumes equal over the replicates have no Monte Carlo error: the interval is the mean
    spread = error > 0
    lower, upper = mean.copy(), mean.copy()
    lower[spread], upper[spread] = stats.t.interval(
        _BAND, n_rep - 1, loc=mean[spread], scale=error[spread]
    )
    # no volume is negative, though the interval of a few unequal ones can reach below 0
    lower = np.maximum(lower, 0.0)
    return PowerReport(points, mean, lower, upper, float(sets.levels[0]), names=sets.grid.names)


def _replicates(
    method: Callable[[Any], Any],
    simulator: Callable[..., Any],
    points: FloatArray,
    n_rep: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, Any]:
    # θ repeated n_rep times each, and the method's regions of one observation at each row
    theta = np.repeat(points, n_rep, axis=0)
    regions = method(simulator(theta, rng=rng))
    if isinstance(regions, ConfidenceSets) and len(regions) != len(theta):
        raise ValueError(
            f"method(x) must return one set per observation, {len(theta)}, got {len(regions)}"
        )
    return theta, regions
