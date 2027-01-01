import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from fabulous._arrays import FloatArray, as_columns, as_parameters
from fabulous._brand import FILL
from fabulous._tables import missing_text
from fabulous.plot._axes import (
    _at_most_two,
    _axis,
    _corner,
    _legend,
    _mark,
    _names,
    _observation,
    _show,
    _wrapped,
)
from fabulous.plot._colors import (
    _METHODS,
    _check_series,
    _color,
    _roles,
    _sequential,
    _series,
    _theme,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fabulous._sampled import SampledSets
    from fabulous.grid import Grid
    from fabulous.results import ConfidenceSets, PValues

# half the height of a set's row, whose rows are one apart
_HALF = 0.4
# the area of a member of a sampled set, in points²
_MEMBER = 6


def sets(
    sets: "ConfidenceSets | SampledSets",
    i: int = 0,
    *,
    subset: "Sequence[int | str] | None" = None,
    points: Any = None,
    ax: Any = None,
) -> Any:
    """Draw the sets of observation ``i`` at all their levels, nested.

    In one dimension, one row of intervals per level, the higher levels' wider sets
    lighter; in two, the grid's cells shaded by the number of levels whose set holds
    them, so inner sets are darker; for p > 2, a corner plot of the sets' projections onto
    each pair of axes and each axis, whose panels share their axes. The axes show the
    whole grid, and an empty set is marked as such. For sets that are small beside the grid,
    ``ax.set_xlim`` and ``ax.set_ylim`` on the axis returned zoom in.

    `SampledSets` are drawn in the same layout as points, at most 3,000 members of each set,
    in the color of its level, and the axes show the range of these points.

    Parameters
    ----------
    sets : ConfidenceSets or SampledSets
    i : int, optional
        The observation.
    subset : sequence of int or str, optional
        The parameters to draw, by index or by name, in this order; by default all of them.
        The panels show the same projections of the sets as in the plot of all parameters.
    points : array_like, shape (m, p), optional
        Parameter values to mark, such as the true one, with all the parameters whatever the
        subset: a line in one dimension, a cross in two.
    ax : matplotlib.axes.Axes or array of Axes, optional
        Where to draw: an axis for one or two parameters, and a (k, k) array of axes for k > 2
        of them; new ones by default.

    Returns
    -------
    matplotlib.axes.Axes, or a (k, k) array of Axes for k > 2 parameters drawn

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import fabulous as fab
    >>> grid = fab.Grid.regular([-3, 3], 61)
    >>> mask = (abs(grid.points[:, 0]) <= [[1.0], [2.0]])[None]
    >>> ax = fab.plot.sets(fab.ConfidenceSets(mask, grid, [0.68, 0.95]), points=[[0.5]])
    """
    _observation(i, len(sets))
    grid, mask, depth = sets._drawn(i)
    # members of sampled sets are drawn smaller than the points of a grid, which fill the axes
    k, sampled = len(sets.levels), sets._sampled
    marked = None if points is None else as_parameters("points", points, dim=grid.dim)
    p = grid.dim
    drawn = tuple(range(p)) if subset is None else as_columns("subset", subset, p, grid.names)
    if len(drawn) == 1:
        ax = _axis(ax)
        _levels(ax, grid, drawn[0], mask, sets.levels, sampled)
        _mark(ax, marked, drawn)
        return ax
    if len(drawn) == 2:
        ax = _axis(ax)
        shaded = _shade(ax, grid, drawn, depth, k, sampled)
        _mark(ax, marked, drawn)
        # a cell held by d levels of nested sets is in the set of the d-th largest level
        key = ax.figure.colorbar(shaded, ax=ax, label="level", ticks=range(1, k + 1))
        held = sorted(zip(sets.levels, mask.any(axis=1), strict=True), reverse=True)
        key.set_ticklabels([_or_missing(f"{level:g}", some, sampled) for level, some in held])
        return ax
    axes = _corner(ax, len(drawn))
    for (column, low), (row, high) in itertools.combinations(enumerate(drawn), 2):
        axes[column, row].set_axis_off()
        _shade(axes[row, column], grid, (low, high), depth, k, sampled)
        _mark(axes[row, column], marked, (low, high))
    for j, axis in enumerate(drawn):
        _levels(axes[j, j], grid, axis, mask, sets.levels, sampled)
        _mark(axes[j, j], marked, (axis,))
    return axes


def pvalues(
    pvalues: "PValues",
    i: int = 0,
    *,
    ax: "Axes | None" = None,
    label: str | None = None,
    color: Any = None,
) -> "Axes":
    """Draw the p-values of observation ``i`` over the grid, for p ≤ 2.

    Parameters
    ----------
    pvalues : PValues
    i : int, optional
        The observation.
    ax : matplotlib.axes.Axes, optional
        Where to draw; a new axis by default.
    label : str, optional
        In one dimension, the name in the legend, which one without a label does not get.
    color : color, optional
        In one dimension, ``"frequentist"``, ``"bayes"`` or ``"other"``, the identity's
        colors, or any color of matplotlib; by default the first of the three that no line
        on the axis has, or ``"frequentist"`` when lines have all three, so a fourth series
        needs a color of its own.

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
    _observation(i, len(pvalues))
    grid, values = pvalues.grid, pvalues.values[i]
    _at_most_two(grid.dim, "pvalues' grid")
    _check_series(grid.dim, label, color)
    ax = _axis(ax)
    if grid.dim == 1:
        order = np.argsort(grid.points[:, 0])
        ax.plot(grid.points[order, 0], values[order], color=_series(ax, color), label=label)
        if label is not None:
            ax.legend()
        ax.set_ylim(0, 1)
        ax.set_ylabel("p-value")
        _names(ax, grid.names, 1, (0,))
    else:
        image = _image(ax, grid, (0, 1), values, cmap=_sequential(ax), vmin=0, vmax=1)
        ax.figure.colorbar(image, ax=ax, label="p-value")
    return ax


def compare(
    methods: Mapping[str, "ConfidenceSets"],
    i: int = 0,
    *,
    level: float | None = None,
    points: Any = None,
    color: "Mapping[str, Any] | None" = None,
    ax: "Axes | None" = None,
) -> "Axes":
    """Draw the sets of several region methods for observation ``i`` at one level, p ≤ 2.

    In one dimension, one row of intervals per method, named on the axis; in two, each
    method's set as the outline of its cells on a regular grid, or its points otherwise,
    for at most three methods. The axes show the whole of the grids, and an empty set is
    marked as such.

    Parameters
    ----------
    methods : mapping of str to ConfidenceSets
        Each method's sets by name, on grids of the same dimension.
    i : int, optional
        The observation.
    level : float, optional
        The level, among each method's levels; required when any has several.
    points : array_like, shape (m, p), optional
        Parameter values to mark, such as the true one: a line in one dimension, a cross in
        two.
    color : mapping of str to color, optional
        The colors of the methods named: ``"frequentist"``, ``"bayes"`` or ``"other"``, the
        identity's colors, or any color of matplotlib. The other methods take those of the
        three that it leaves, in order, and in one dimension repeat them after the last.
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
    if any(not hasattr(each, "grid") for each in methods.values()):
        raise TypeError("methods must map names to ConfidenceSets, which have a grid")
    chosen = {name: each._one_level(level) for name, each in methods.items()}
    dims = {each.grid.dim for each in chosen.values()}
    if len(dims) > 1:
        raise ValueError(f"methods must have grids of one dimension, got {sorted(dims)}")
    grid = next(iter(chosen.values())).grid
    _at_most_two(grid.dim, "methods' grids")
    for each in chosen.values():
        _observation(i, len(each))
    if grid.dim == 2 and len(chosen) > len(_METHODS):
        raise ValueError(
            f"methods must be at most {len(_METHODS)} in two dimensions, one per color of "
            f"the identity other than the alert, got {len(chosen)}; compare more in one "
            "dimension, where each row is named, or over several plots"
        )
    marked = None if points is None else as_parameters("points", points, dim=grid.dim)
    if unknown := (color or {}).keys() - chosen.keys():
        raise ValueError(f"color must be by the names of methods, got {sorted(unknown)}")
    ax = _axis(ax)
    roles = _roles(ax)
    given = {name: _color(roles, value) for name, value in (color or {}).items()}
    # in one dimension the rows are named, so their colors may repeat
    left = itertools.cycle([c for c in roles.values() if c not in given.values()] or roles.values())
    colors = {name: given.get(name) or next(left) for name in chosen}
    if grid.dim == 1:
        for row, (name, each) in enumerate(chosen.items()):
            _row(ax, each.grid, 0, each.mask[i, 0], row, colors[name])
        ax.set_yticks(range(len(chosen)), [_wrapped(name) for name in chosen])
    else:
        # translucent cells outlined in their color, or solid points, the largest set
        # first so that smaller ones show over it
        regular = grid.shape is not None and grid.spacing is not None
        for name in sorted(chosen, key=lambda name: -chosen[name].mask[i, 0].sum()):
            each, color = chosen[name], colors[name]
            inside = each.mask[i, 0].astype(np.intp)
            alpha = FILL if regular else None
            _image(ax, each.grid, (0, 1), inside, blank=True, cmap=_single(color), alpha=alpha)
            _outline(ax, each.grid, (0, 1), inside, color)
        for name, color in colors.items():
            label = _or_missing(_wrapped(name), chosen[name].mask[i, 0].any())
            ax.fill([], [], facecolor=(color, FILL if regular else 1), edgecolor=color, label=label)
    _mark(ax, marked, tuple(range(grid.dim)))
    if grid.dim == 2:
        _legend(ax)
    _names(ax, grid.names, grid.dim, tuple(range(grid.dim)))
    return ax


def _or_missing(name: str, some: Any, sampled: bool = False) -> str:
    return name if some else f"{name} ({missing_text(sampled)})"


def _levels(
    ax: Any, grid: "Grid", axis: int, masks: Any, levels: FloatArray, sampled: bool
) -> None:
    # each level's row in the shade of the 2-D cells as deep as its set: the number of
    # levels at or above it, so the widest set is the lightest and equal levels match;
    # outlined in the full color, which carries the contrast of the lightest (DECISIONS #56)
    depth = (levels[None, :] >= levels[:, None]).sum(axis=1)
    shades = _sequential(ax)(depth / len(levels))
    edge = _theme(ax)["frequentist"]
    for row, mask in enumerate(masks):
        _row(ax, grid, axis, mask, row, shades[row], edge, sampled)
    ax.set_yticks(range(len(masks)), [f"{level:g}" for level in levels])
    ax.set_ylabel("level")
    _names(ax, grid.names, grid.dim, (axis,))


def _row(
    ax: Any,
    grid: "Grid",
    axis: int,
    mask: Any,
    row: int,
    color: Any,
    edge: Any = None,
    sampled: bool = False,
) -> None:
    # a set projected onto one axis, at height row: the runs of its cells on a regular
    # grid, its points or members otherwise; outlined in edge, if given
    if sampled:
        # a thin bar for each member, so that a row looks like an interval and shows its gaps
        x = grid.points[mask, axis]
        ax.vlines(x, row - _HALF, row + _HALF, color=color, linewidth=1)
    elif grid.shape is None or grid.spacing is None:
        x = grid.points[mask, axis]
        ax.scatter(x, np.full(len(x), row), color=color, s=4, edgecolors=edge, linewidths=0.3)
    else:
        inside = _project(grid.shape, mask, (axis,)).astype(int)
        steps = np.diff(np.concatenate([[0], inside, [0]]))
        starts, stops = np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)
        edges = _edges(grid, axis)
        bars = list(zip(edges[starts], edges[stops] - edges[starts], strict=True))
        drawn = ax.broken_barh(
            bars, (row - _HALF, 2 * _HALF), facecolor=color, edgecolor=edge, linewidth=0.8
        )
        # no margin beyond the grid's bounds, as a map of cells has none
        drawn.sticky_edges.x.extend(grid.bounds[axis])
    if not mask.any():
        _write(ax, missing_text(sampled), (0.03, row), ax.get_yaxis_transform(), "left")
    _show(ax, np.column_stack([grid.bounds[axis], [row - _HALF, row + _HALF]]))


def _write(ax: Any, text: str, at: tuple[float, float], transform: Any, ha: str) -> None:
    muted = _theme(ax)["muted"]
    ax.text(*at, text, transform=transform, ha=ha, va="center", color=muted)


def _shade(ax: Any, grid: "Grid", axes: tuple[int, ...], depth: Any, k: int, sampled: bool) -> Any:
    # the cells shaded by depth, the number of levels whose set holds them, one color per
    # depth 1..k centered on its integer so that a colorbar labels each; cells of no set
    # are left blank
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(_sequential(ax)(np.arange(1, k + 1) / k))
    norm = BoundaryNorm(np.arange(k + 1) + 0.5, k)
    size = {"s": _MEMBER} if sampled else {}
    shaded = _image(ax, grid, axes, depth, blank=True, cmap=cmap, norm=norm, **size)
    _outline(ax, grid, axes, depth, _theme(ax)["frequentist"])
    if not depth.any():
        _write(ax, missing_text(sampled), (0.5, 0.5), ax.transAxes, "center")
    return shaded


def _image(
    ax: Any, grid: "Grid", axes: tuple[int, ...], values: Any, blank: bool = False, **kwargs: Any
) -> Any:
    # values on two axes: the cells of a regular grid, at their maximum over the other
    # axes; colored points otherwise; zeros left out when blank
    _names(ax, grid.names, grid.dim, axes)
    _show(ax, grid.bounds[list(axes)].T)
    if grid.shape is None or grid.spacing is None:
        # the largest values drawn last, so that overlapping points show the maximum
        order = np.argsort(values, kind="stable")
        if blank:
            order = order[values[order] > 0]
        x, y = grid.points[order][:, list(axes)].T
        return ax.scatter(x, y, c=values[order], **kwargs)
    image = _project(grid.shape, values, axes).T
    if blank:
        image = np.ma.masked_equal(image, 0)
    return ax.pcolormesh(_edges(grid, axes[0]), _edges(grid, axes[1]), image, **kwargs)


def _project(shape: tuple[int, ...], values: Any, axes: tuple[int, ...]) -> Any:
    # the maximum over the other axes, of a regular grid's values in its point order, as an
    # array over the axes in the order given
    others = tuple(j for j in range(len(shape)) if j not in axes)
    array = np.asarray(values).reshape(shape)
    projected = array.max(axis=others) if others else array
    return projected if axes == tuple(sorted(axes)) else projected.T


def _edges(grid: "Grid", axis: int) -> FloatArray:
    # the cell edges of a regular grid along one axis, the outer half cells clipped to
    # its bounds as in ConfidenceSets.intervals
    low, high = grid.bounds[axis]
    size, spacing = np.asarray(grid.shape)[axis], np.asarray(grid.spacing)[axis]
    return np.asarray(np.clip(low + (np.arange(size + 1) - 0.5) * spacing, low, high), np.float64)


def _outline(ax: Any, grid: "Grid", axes: tuple[int, ...], values: Any, color: Any) -> None:
    # the boundary of the nonzero cells of a regular grid, as a solid line: a contour at
    # one half between cell centers (DECISIONS #36); points on other grids need none
    if grid.shape is None or grid.spacing is None:
        return
    centers = [
        grid.bounds[axis][0] + np.arange(grid.shape[axis]) * grid.spacing[axis] for axis in axes
    ]
    inside = (_project(grid.shape, values, axes) > 0).T.astype(float)
    if 0 < inside.mean() < 1:
        ax.contour(*centers, inside, levels=[0.5], colors=[color], linewidths=0.8)


def _single(color: Any) -> Any:
    from matplotlib.colors import ListedColormap

    return ListedColormap([color])
