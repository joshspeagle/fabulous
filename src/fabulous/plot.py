"""Plots of confidence sets, p-values and diagnostics on matplotlib axes (spec §12)."""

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
    grid, depth = sets.grid, sets.mask[i].sum(axis=0)
    if grid.dim == 1:
        ax = _axis(ax)
        _rows(ax, grid.points[:, 0], sets.mask[i], [f"{level:g}" for level in sets.levels])
        ax.set_ylabel("level")
        _names(ax, grid, (0,))
        return ax
    if grid.dim == 2:
        ax = _axis(ax)
        _shade(ax, grid, (0, 1), depth, len(sets.levels))
        return ax
    return _corner(ax, grid, depth, len(sets.levels))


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
        _names(ax, grid, (0,))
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
        under = report.upper < report.level
        ring = report.theta[under]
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
    chosen = {name: _level(each, level) for name, each in methods.items()}
    dims = {each.grid.dim for each in chosen.values()}
    if len(dims) > 1:
        raise ValueError(f"methods must have grids of one dimension, got {sorted(dims)}")
    grid = next(iter(chosen.values())).grid
    _at_most_two(grid.dim, "compare")
    ax = _axis(ax)
    if grid.dim == 1:
        for row, each in enumerate(chosen.values()):
            _runs(ax, each.grid.points[:, 0], each.mask[i, 0], row, f"C{row}")
        ax.set_yticks(range(len(chosen)), list(chosen))
    else:
        for row, (name, each) in enumerate(chosen.items()):
            _outline(ax, each.grid, each.mask[i, 0], f"C{row}", name)
        ax.legend()
    _names(ax, grid, tuple(range(grid.dim)))
    return ax


def _axis(ax: Any) -> "Axes":
    if ax is None:
        import matplotlib.pyplot as plt

        ax = plt.subplots()[1]
    return cast("Axes", ax)


def _at_most_two(dim: int, name: str) -> None:
    if dim > 2:
        raise ValueError(f"{name} draws one or two dimensions, got {dim}; plot projections")


def _level(each: "ConfidenceSets", level: float | None) -> "ConfidenceSets":
    if level is None:
        if len(each.levels) > 1:
            raise ValueError(
                f"level is required for sets of several levels, one of {each.levels.tolist()}"
            )
        return each
    return each.at(level)


def _names(ax: Any, grid: "Grid", axes: tuple[int, ...]) -> None:
    names = grid.names or tuple(f"θ{j + 1}" for j in range(grid.dim))
    ax.set_xlabel(names[axes[0]])
    if len(axes) > 1:
        ax.set_ylabel(names[axes[1]])


def _rows(ax: Any, x: FloatArray, masks: Any, labels: list[str]) -> None:
    # one row of intervals per mask
    for row, mask in enumerate(masks):
        _runs(ax, x, mask, row, "C0")
    ax.set_yticks(range(len(masks)), labels)


def _runs(ax: Any, x: FloatArray, inside: Any, row: int, color: str) -> None:
    # the accepted grid points of one axis as intervals of their cells, each cell
    # reaching halfway to its neighbors
    order = np.argsort(x)
    x, inside = x[order], np.asarray(inside)[order]
    if len(x) == 1:
        edges = np.array([x[0] - 0.5, x[0] + 0.5])
    else:
        middle = (x[1:] + x[:-1]) / 2
        edges = np.concatenate([[2 * x[0] - middle[0]], middle, [2 * x[-1] - middle[-1]]])
    steps = np.diff(np.concatenate([[0], inside.astype(int), [0]]))
    starts, stops = np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)
    bars = list(zip(edges[starts], edges[stops] - edges[starts], strict=True))
    ax.broken_barh(bars, (row - 0.4, 0.8), color=color)


def _band(report: "CoverageReport | PowerReport", ax: "Axes | None", label: str) -> "Axes":
    p = report.theta.shape[1]
    _at_most_two(p, label)
    ax = _axis(ax)
    names = tuple(f"θ{j + 1}" for j in range(p))
    if p == 1:
        order = np.argsort(report.theta[:, 0])
        theta = report.theta[order, 0]
        ax.fill_between(theta, report.lower[order], report.upper[order], alpha=0.3, label="band")
        ax.plot(theta, report.estimate[order], label="estimate")
        ax.set_xlabel(names[0])
        ax.set_ylabel(label)
    else:
        points = ax.scatter(report.theta[:, 0], report.theta[:, 1], c=report.estimate)
        ax.figure.colorbar(points, ax=ax, label=label)
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
    return ax


def _shade(ax: Any, grid: "Grid", axes: tuple[int, int], depth: Any, k: int) -> None:
    # the cells of two axes shaded by depth, the number of levels holding them; cells of
    # no set are left blank
    _image(ax, grid, axes, np.ma.masked_equal(depth, 0), cmap="Blues", vmin=0, vmax=k)


def _image(ax: Any, grid: "Grid", axes: tuple[int, int], values: Any, **kwargs: Any) -> Any:
    # values on two axes of a grid: the cells of a regular grid, their maximum over the
    # other axes; colored points otherwise
    _names(ax, grid, axes)
    if grid.shape is None or grid.spacing is None:
        shown = ~np.ma.getmaskarray(values)
        x, y = grid.points[shown][:, list(axes)].T
        return ax.scatter(x, y, c=np.ma.getdata(values)[shown], **kwargs)
    edges = [_edges(grid.bounds[j], grid.shape[j], grid.spacing[j]) for j in axes]
    return ax.pcolormesh(*edges, _project(grid.shape, values, axes).T, **kwargs)


def _project(shape: tuple[int, ...], values: Any, axes: tuple[int, ...]) -> Any:
    # the maximum over the other axes of a regular grid's values
    others = tuple(j for j in range(len(shape)) if j not in axes)
    return np.ma.asarray(values).reshape(shape).max(axis=others)


def _edges(bounds: FloatArray, size: int, spacing: float) -> FloatArray:
    # the cell edges of one axis of a regular grid, clipped to its bounds
    low, high = bounds
    return np.asarray(np.clip(low + (np.arange(size + 1) - 0.5) * spacing, low, high), np.float64)


def _outline(ax: Any, grid: "Grid", inside: Any, color: str, label: str) -> None:
    if grid.shape is None:
        ax.scatter(*grid.points[inside].T, color=color, s=4, label=label)
        return
    centers = [np.unique(grid.points[:, j]) for j in range(2)]
    ax.contour(*centers, np.asarray(inside).reshape(grid.shape).T, levels=[0.5], colors=color)
    ax.plot([], [], color=color, label=label)


def _corner(ax: Any, grid: "Grid", depth: Any, k: int) -> Any:
    p = grid.dim
    if ax is None:
        import matplotlib.pyplot as plt

        ax = plt.subplots(p, p, figsize=(2.5 * p, 2.5 * p), squeeze=False)[1]
    if np.shape(ax) != (p, p):
        raise ValueError(f"ax must be a ({p}, {p}) array of axes for p = {p}, got {np.shape(ax)}")
    for row in range(p):
        for column in range(p):
            each = ax[row, column]
            if column > row:
                each.set_axis_off()
            elif column == row:
                if grid.shape is None:
                    projected, x = depth, grid.points[:, row]
                else:
                    projected = _project(grid.shape, depth, (row,))
                    x = np.unique(grid.points[:, row])
                masks = [projected > level for level in range(k)]
                _rows(each, x, masks, [""] * k)
                _names(each, grid, (row,))
            else:
                _shade(each, grid, (column, row), depth, k)
    return ax
