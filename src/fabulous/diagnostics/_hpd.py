import warnings
from typing import Any

import numpy as np
from scipy import special

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_levels,
    as_observations,
    as_parameters,
    blocks,
    check_paired,
    user_stacklevel,
)
from fabulous._torch import evaluation_mode
from fabulous.grid import Grid, _as_grid
from fabulous.models import as_posterior
from fabulous.statistics import LogPosterior, _batch, _cross
from fabulous.warnings import GridWarning

# A region's grid mass exceeds the level by up to the mass of the last point it takes, and
# the coverage of the indicators then errs by a fraction of that mass. With equal weights
# the last point holds more than a limit when the points above the limit hold the level. On
# Gaussian, Laplace and exponential posteriors in 1 to 3 dimensions, at levels 0.5 to 0.99,
# the error of the average coverage is at most 0.016 with a limit of 0.05, and up to 0.06
# with one of 0.1 (DECISIONS #207)
_HEAVY_POINT = 0.05
# A region that lies on one value of a parameter can hold many points along the others, each
# of little mass, so the values of each parameter are judged too: the region is about one
# value thick when a value that holds more than half of the mass holds the level
_HEAVY_VALUE = 0.5


class _LogDensity(LogPosterior):
    # without the warning of LogPosterior: a region is normalized over its grid, so a factor
    # of x that the density leaves out cancels
    def __init__(self, posterior: Any):
        self.posterior = as_posterior(posterior)


def hpd_indicators(posterior: Any, theta: Any, x: Any, grid: Any, level: Any) -> BoolArray:
    """Whether θᵢ is in the highest-posterior-density region of xᵢ, at one or more levels.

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
        A Gaussian posterior's 90% region needs a spacing of at most about 0.35 posterior
        standard deviations in one dimension, and 1 in two.
    level : float or array_like, shape (L,)
        The credible level, in (0, 1), or a sequence of levels, which share the density
        evaluations.

    Returns
    -------
    ndarray of bool, shape (n,) for one level, or (n, L) for any sequence of L levels,
    one included

    Warns
    -----
    GridWarning
        With the number of regions that are too narrow for the grid: those whose level is
        reached by grid points that each hold more than 5% of the posterior's mass, or, on a
        regular grid of several parameters, by one value of a parameter that holds more than
        half of the mass. A region that is thin in a direction between the axes, or that the
        grid's bounds cut, is not detected. A grid that holds every value of a discrete
        parameter can be counted although it is complete.

    Notes
    -----
    Costs n · (m + 1) posterior density evaluations, whatever the number of levels. They are
    evaluated in blocks of about 65,000, or of one observation when m is larger, so memory
    grows with n + m.

    Examples
    --------
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> grid = fab.Grid.regular([-6, 6], 601)
    >>> fab.hpd_indicators(model.posterior, [[0.5], [3.0]], [[0.0], [0.0]], grid, 0.9)
    array([ True, False])
    """
    statistic = _LogDensity(posterior)
    grid = _as_grid("grid", grid)
    levels = as_levels("level", level)
    theta_array = as_parameters("theta", theta, dim=grid.dim)
    x_array = as_observations("x", x)
    check_paired(theta_array, x_array)
    density = -statistic.paired(theta_array, x_array)
    inside = np.empty((len(theta_array), levels.size), dtype=bool)
    coarse = np.empty(inside.shape, dtype=bool)
    with evaluation_mode(statistic.posterior):
        for rows in blocks(len(theta_array), len(grid)):
            log_density = _log_density(statistic, x_array, grid, rows)
            mass = _mass(log_density, grid, rows)
            # θ is in the HPD region when the grid mass of strictly higher density is below
            # the level: no sort is needed
            above = np.where(log_density > density[rows, None], mass, 0.0).sum(axis=1)
            inside[rows] = above[:, None] < levels
            coarse[rows] = _coarse(mass, np.atleast_1d(levels), grid)
    if coarse.any():
        warnings.warn(
            f"{coarse.sum()} of {coarse.size} highest-posterior-density regions are too narrow "
            "for the grid, so the coverage of those regions can be wrong by several percentage "
            "points; use a grid of smaller spacing",
            GridWarning,
            stacklevel=user_stacklevel(),
        )
    return inside if levels.ndim else inside[:, 0]


def _log_density(statistic: LogPosterior, x: Any, grid: Grid, rows: slice) -> FloatArray:
    # log π̂(θⱼ | xᵢ) of a block of observations at every grid point, (N, m); an error names
    # the observation among all of them
    values = -_cross(statistic._evaluate, x[rows], grid.points, _batch(None, x, grid.dim))
    bad = np.isnan(values) | np.isposinf(values)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        raise ValueError(
            f"the log posterior is {values[i, j]} at observation {rows.start + i} and grid "
            f"point {j}"
        )
    return values


def _mass(log_density: FloatArray, grid: Grid, rows: slice) -> FloatArray:
    # the share of each observation's posterior mass at each grid point
    log_mass = log_density
    if grid.weights is not None:
        with np.errstate(divide="ignore"):
            log_mass = log_density + np.log(grid.weights)
    total = special.logsumexp(log_mass, axis=1, keepdims=True)
    if not np.isfinite(total).all():
        empty = rows.start + np.flatnonzero(~np.isfinite(total[:, 0]))
        raise ValueError(
            f"the posterior has no finite, positive mass on the grid for observations "
            f"{empty[:5].tolist()}; a grid that covers its support is needed"
        )
    return np.asarray(np.exp(log_mass - total), np.float64)


def _coarse(mass: FloatArray, levels: FloatArray, grid: Grid) -> BoolArray:
    # whether the grid is too coarse for each region, (N, L): the points, or the values of a
    # parameter, that each hold more than their limit reach the level together
    heavy = [(mass, _HEAVY_POINT)]
    if grid.shape is not None and grid.dim > 1:
        mesh, axes = mass.reshape(-1, *grid.shape), range(1, grid.dim + 1)
        for axis in axes:
            others = tuple(k for k in axes if k != axis)
            heavy.append((mesh.sum(axis=others), _HEAVY_VALUE))
    coarse = np.zeros((len(mass), len(levels)), dtype=bool)
    for masses, limit in heavy:
        coarse |= np.where(masses > limit, masses, 0.0).sum(axis=1)[:, None] >= levels
    return coarse
