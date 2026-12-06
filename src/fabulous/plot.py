"""Plots of confidence sets, p-values and diagnostics on matplotlib axes (spec §12)."""

import itertools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from fabulous._arrays import FloatArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fabulous.diagnostics import CoverageReport, PowerReport
    from fabulous.grid import Grid
    from fabulous.results import ConfidenceSets, PValues

__all__ = ["compare", "coverage", "power", "pvalues", "sets"]


def sets(sets: "ConfidenceSets", i: int = 0, *, ax: Any = None) -> Any:
    """Draw the sets of observation ``i`` at all their levels, nested.

    In one dimension, one row of intervals per level; in two, the grid's cells shaded by
    the number of levels whose set holds them, so inner sets are darker; for p > 2, a
    corner plot of the sets' projections onto each pair of axes and each axis.

    Parameters
    ----------
    sets : ConfidenceSets
    i : int, optional
        The observation.
    ax : matplotlib.axes.Axes or array of Axes, optional
        Where to draw: an axis for p ≤ 2, a (p, p) array of axes for p > 2; new ones by
        default.

    Returns
    -------
    matplotlib.axes.Axes, or a (p, p) array of Axes for p > 2

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import fabulous as fab
    >>> grid = fab.Grid.regular([-3, 3], 61)
    >>> mask = (abs(grid.points[:, 0]) <= [[1.0], [2.0]])[None]
    >>> ax = fab.plot.sets(fab.ConfidenceSets(mask, grid, [0.68, 0.95]))
    """
    grid, k = sets.grid, len(sets.levels)
    labels = [f"{level:g}" for level in sets.levels]
    if grid.dim == 1:
        ax = _axis(ax)
        _levels(ax, grid, 0, sets.mask[i], labels)
        ax.set_ylabel("level")
        return ax
    depth = sets.mask[i].sum(axis=0, dtype=np.uint8)
    if grid.dim == 2:
        ax = _axis(ax)
        _shade(ax, grid, (0, 1), depth, k)
        return ax
    p = grid.dim
    axes = _axis(ax, (p, p))
    for low, high in itertools.combinations(range(p), 2):
        axes[low, high].set_axis_off()
        _shade(axes[high, low], grid, (low, high), depth, k)
    for axis in range(p):
        _levels(axes[axis, axis], grid, axis, sets.mask[i], labels)
    return axes


def pvalues(pvalues: "PValues", i: int = 0, *, ax: "Axes | None" = None) -> "Axes":
    """Draw the p-values of observation ``i`` over the grid, for p ≤ 2.

    Parameters
    ----------
    pvalues : PValues
    i : int, optional
        The observation.
    ax : matplotlib.axes.Axes, optional
        Where to draw; a new axis by default.

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np
    >>> import fabulous as fab
    >>> grid = fab.Grid.regular([-3, 3], 61)
    >>> ax = fab.plot.pvalues(fab.PValues(np.exp(-grid.points.T**2), grid))
    """
    grid, values = pvalues.grid, pvalues.values[i]
    _at_most_two(grid.dim, "pvalues")
    ax = _axis(ax)
    if grid.dim == 1:
        order = np.argsort(grid.points[:, 0])
        ax.plot(grid.points[order, 0], values[order])
        ax.set_ylim(0, 1)
        ax.set_ylabel("p-value")
        _names(ax, grid.names, 1, (0,))
    else:
        image = _image(ax, grid, (0, 1), values, vmin=0, vmax=1)
        ax.figure.colorbar(image, ax=ax, label="p-value")
    return ax


def coverage(report: "CoverageReport", *, ax: "Axes | None" = None) -> "Axes":
    """Draw estimated coverage with its band and the nominal level, for p ≤ 2.

    In one dimension, the estimate against θ with its band; in two, the estimate as
    colored points, with a ring around those whose upper band is below the nominal level.

    Parameters
    ----------
    report : CoverageReport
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
    >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.85, 0.6], [0.95, 0.8], 0.9)
    >>> ax = fab.plot.coverage(report)
    """
    ax = _band(report, ax, "coverage")
    if report.theta.shape[1] == 1:
        ax.axhline(report.level, color="k", linestyle="--", label="nominal")
        ax.legend()
    else:
        ring = report.undercovered()
        ax.scatter(ring[:, 0], ring[:, 1], facecolors="none", edgecolors="r", s=80)
    return ax


def power(report: "PowerReport", *, ax: "Axes | None" = None) -> "Axes":
    """Draw the expected set volume with its band, for p ≤ 2.

    Parameters
    ----------
    report : PowerReport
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
    >>> ax = fab.plot.power(report)
    """
    return _band(report, ax, "expected volume")


def compare(
    methods: Mapping[str, "ConfidenceSets"],
    i: int = 0,
    *,
    level: float | None = None,
    ax: "Axes | None" = None,
) -> "Axes":
    """Draw the sets of several region methods for observation ``i`` at one level, p ≤ 2.

    In one dimension, one row of intervals per method; in two, each method's set as the
    outline of its cells on a regular grid, or its points otherwise.

    Parameters
    ----------
    methods : mapping of str to ConfidenceSets
        Each method's sets by name, on grids of the same dimension.
    i : int, optional
        The observation.
    level : float, optional
        The level, among each method's levels; required when any has several.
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
    >>> grid = fab.Grid.regular([-3, 3], 61)
    >>> wide = fab.ConfidenceSets((abs(grid.points.T) <= 2)[None], grid, 0.9)
    >>> narrow = fab.ConfidenceSets((abs(grid.points.T) <= 1)[None], grid, 0.9)
    >>> ax = fab.plot.compare({"wide": wide, "narrow": narrow})
    """
    if not methods:
        raise ValueError("methods must name at least one method's sets")
    chosen = {name: each._one_level(level) for name, each in methods.items()}
    dims = {each.grid.dim for each in chosen.values()}
    if len(dims) > 1:
        raise ValueError(f"methods must have grids of one dimension, got {sorted(dims)}")
    grid = next(iter(chosen.values())).grid
    _at_most_two(grid.dim, "compare")
    ax = _axis(ax)
    for row, (name, each) in enumerate(chosen.items()):
        if grid.dim == 1:
            _row(ax, each.grid, 0, each.mask[i, 0], row, f"C{row}")
        else:
            _outline(ax, each.grid, each.mask[i, 0], f"C{row}", name)
    if grid.dim == 1:
        ax.set_yticks(range(len(chosen)), list(chosen))
    else:
        ax.legend()
    _names(ax, grid.names, grid.dim, tuple(range(grid.dim)))
    return ax


def _axis(ax: Any, shape: tuple[int, int] | None = None) -> Any:
    # the given axis, or (p, p) array of axes, or a new one
    if ax is None:
        import matplotlib.pyplot as plt

        if shape is None:
            return plt.subplots()[1]
        return plt.subplots(*shape, figsize=(2.5 * shape[1], 2.5 * shape[0]), squeeze=False)[1]
    if shape is not None and np.shape(ax) != shape:
        raise ValueError(
            f"ax must be a {shape} array of axes for p = {shape[0]}, got {np.shape(ax)}"
        )
    return ax


def _at_most_two(dim: int, name: str) -> None:
    if dim > 2:
        raise ValueError(f"{name} draws one or two dimensions, got {dim}; plot projections")


def _names(ax: Any, names: tuple[str, ...] | None, p: int, axes: tuple[int, ...]) -> None:
    names = names or tuple(f"θ{j + 1}" for j in range(p))
    ax.set_xlabel(names[axes[0]])
    if len(axes) > 1:
        ax.set_ylabel(names[axes[1]])


def _levels(ax: Any, grid: "Grid", axis: int, masks: Any, labels: list[str]) -> None:
    for row, mask in enumerate(masks):
        _row(ax, grid, axis, mask, row, "C0")
    ax.set_yticks(range(len(masks)), labels)
    _names(ax, grid.names, grid.dim, (axis,))


def _row(ax: Any, grid: "Grid", axis: int, mask: Any, row: int, color: str) -> None:
    # a set projected onto one axis, at height row: the runs of its cells on a regular
    # grid, its points otherwise
    if grid.shape is None or grid.spacing is None:
        x = grid.points[mask, axis]
        ax.scatter(x, np.full(len(x), row), color=color, s=4)
        return
    inside = _project(grid.shape, mask, (axis,)).astype(int)
    steps = np.diff(np.concatenate([[0], inside, [0]]))
    starts, stops = np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)
    edges = _edges(grid, axis)
    bars = list(zip(edges[starts], edges[stops] - edges[starts], strict=True))
    ax.broken_barh(bars, (row - 0.4, 0.8), color=color)


def _band(report: "CoverageReport | PowerReport", ax: "Axes | None", label: str) -> "Axes":
    p = report.theta.shape[1]
    _at_most_two(p, label)
    ax = cast("Axes", _axis(ax))
    _names(ax, None, p, tuple(range(p)))
    if p == 1:
        order = np.argsort(report.theta[:, 0])
        theta = report.theta[order, 0]
        ax.fill_between(theta, report.lower[order], report.upper[order], alpha=0.3, label="band")
        ax.plot(theta, report.estimate[order], label="estimate")
        ax.set_ylabel(label)
    else:
        points = ax.scatter(report.theta[:, 0], report.theta[:, 1], c=report.estimate)
        ax.figure.colorbar(points, ax=ax, label=label)
    return ax


def _shade(ax: Any, grid: "Grid", axes: tuple[int, int], depth: Any, k: int) -> None:
    # the cells shaded by depth, the number of levels whose set holds them; cells of no
    # set are left blank
    _image(ax, grid, axes, depth, blank=True, cmap="Blues", vmin=0, vmax=k)


def _image(
    ax: Any, grid: "Grid", axes: tuple[int, int], values: Any, blank: bool = False, **kwargs: Any
) -> Any:
    # values on two axes: the cells of a regular grid, at their maximum over the other
    # axes; colored points otherwise; zeros left out when blank
    _names(ax, grid.names, grid.dim, axes)
    if grid.shape is None or grid.spacing is None:
        shown = values > 0 if blank else slice(None)
        x, y = grid.points[shown][:, list(axes)].T
        return ax.scatter(x, y, c=values[shown], **kwargs)
    image = _project(grid.shape, values, axes).T
    if blank:
        image = np.ma.masked_equal(image, 0)
    return ax.pcolormesh(_edges(grid, axes[0]), _edges(grid, axes[1]), image, **kwargs)


def _project(shape: tuple[int, ...], values: Any, axes: tuple[int, ...]) -> Any:
    # the maximum over the other axes, of a regular grid's values in its point order
    others = tuple(j for j in range(len(shape)) if j not in axes)
    array = np.asarray(values).reshape(shape)
    return array.max(axis=others) if others else array


def _edges(grid: "Grid", axis: int) -> FloatArray:
    # the cell edges of a regular grid along one axis, the outer half cells clipped to
    # its bounds as in ConfidenceSets.intervals
    low, high = grid.bounds[axis]
    size, spacing = np.asarray(grid.shape)[axis], np.asarray(grid.spacing)[axis]
    return np.asarray(np.clip(low + (np.arange(size + 1) - 0.5) * spacing, low, high), np.float64)


def _outline(ax: Any, grid: "Grid", inside: Any, color: str, label: str) -> None:
    # a set's boundary on a regular grid, with a line for the legend; its points otherwise
    if grid.shape is None or grid.spacing is None:
        ax.scatter(*grid.points[inside].T, color=color, s=4, label=label)
        return
    centers = [grid.bounds[j, 0] + np.arange(grid.shape[j]) * grid.spacing[j] for j in range(2)]
    ax.contour(*centers, np.asarray(inside).reshape(grid.shape).T, levels=[0.5], colors=color)
    ax.plot([], [], color=color, label=label)
