from typing import Any

import numpy as np
from scipy import special

from fabulous._arrays import BoolArray, as_levels, as_parameters, check_paired
from fabulous.grid import _as_grid
from fabulous.models import as_posterior
from fabulous.statistics import LogPosterior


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
    level : float or array_like, shape (L,)
        The credible level, in (0, 1), or a sequence of levels, which share the density
        evaluations.

    Returns
    -------
    ndarray of bool, shape (n,) for one level, or (n, L) for any sequence of L levels,
    one included

    Notes
    -----
    Costs n · (m + 1) posterior density evaluations, whatever the number of levels.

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
    return above[:, None] < levels if levels.ndim else above < levels
