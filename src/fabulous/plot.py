"""Plots of confidence sets, p-values and diagnostics on matplotlib axes (spec §12)."""

import itertools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from fabulous._arrays import FloatArray
from fabulous._brand import FILL, THEMES

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fabulous.diagnostics import CoverageReport, PowerReport
    from fabulous.grid import Grid
    from fabulous.results import ConfidenceSets, PValues

__all__ = ["compare", "coverage", "power", "pvalues", "sets", "style"]


# the cycle's index of the alert, which marks under-coverage alone (DECISIONS #39)
_ALERT = 3


def style(theme: str = "light") -> dict[str, Any]:
    """Return the matplotlib settings of fabulous's identity, for ``rc_context``.

    The color cycle is the frequentist color, the Bayes color, a third color for a series
        that is neither, and the alert color. The plots of this module draw sets, calibration and
        coverage in ``C0`` and under-coverage in ``C3``, and ``compare`` gives its methods the
        cycle's colors other than ``C3`` in order. The nominal level is drawn in the axes' edge
        color, and maps of values run from a tint of ``C0`` over the axes' background to ``C0``, in
        the style in force when a plot is called. Fonts are left to the user's setup.

        Parameters
        ----------
        theme : {"light", "dark"}, optional
            The background the figures are shown on.

        Returns
        -------
        dict
            matplotlib settings (rcParams) by name.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([-3, 3], 61)
        >>> sets = fab.ConfidenceSets((abs(grid.points[:, 0]) <= 1.0)[None, None], grid, [0.68])
        >>> with matplotlib.rc_context(fab.plot.style("dark")):
        ...     ax = fab.plot.sets(sets)
    """
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}, got {theme!r}")
    from matplotlib.rcsetup import cycler

    c = THEMES[theme]
    return {
        "figure.facecolor": c["background"],
        "axes.facecolor": c["background"],
        "axes.edgecolor": c["nominal"],
        "axes.labelcolor": c["ink"],
        "text.color": c["ink"],
        "xtick.color": c["muted"],
        "ytick.color": c["muted"],
        "legend.labelcolor": c["ink"],
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "axes.prop_cycle": cycler(color=[c["frequentist"], c["bayes"], c["other"], c["alert"]]),
    }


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
    _observation(i, len(sets))
    grid, k = sets.grid, len(sets.levels)
    labels = [f"{level:g}" for level in sets.levels]
    if grid.dim == 1:
        ax = _axis(ax)
        _levels(ax, grid, 0, sets.mask[i], labels)
        ax.set_ylabel("level")
        return ax
    depth = sets.mask[i].sum(axis=0)
    if grid.dim == 2:
        ax = _axis(ax)
        shaded = _shade(ax, grid, (0, 1), depth, k)
        # a cell held by d levels of nested sets is in the set of the d-th largest level
        key = ax.figure.colorbar(shaded, ax=ax, label="level", ticks=range(1, k + 1))
        key.set_ticklabels([f"{level:g}" for level in sorted(sets.levels, reverse=True)])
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
    _observation(i, len(pvalues))
    grid, values = pvalues.grid, pvalues.values[i]
    _at_most_two(grid.dim, "pvalues' grid")
    ax = _axis(ax)
    if grid.dim == 1:
        order = np.argsort(grid.points[:, 0])
        ax.plot(grid.points[order, 0], values[order], color=_color("C0"))
        ax.set_ylim(0, 1)
        ax.set_ylabel("p-value")
        _names(ax, grid.names, 1, (0,))
    else:
        image = _image(ax, grid, (0, 1), values, cmap=_sequential(ax), vmin=0, vmax=1)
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
        nominal = ax.spines["left"].get_edgecolor()
        ax.axhline(report.level, color=nominal, linestyle="--", label="nominal")
        ax.legend()
    else:
        ring = report.undercovered()
        ax.scatter(ring[:, 0], ring[:, 1], facecolors="none", edgecolors=_color(f"C{_ALERT}"), s=80)
    return ax


def power(report: "PowerReport", *, ax: "Axes | None" = None) -> "Axes":
    """Draw the expected set volume, with its band in one dimension, for p ≤ 2.

    In two dimensions the estimate is drawn as colored points, without its band.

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
    _at_most_two(grid.dim, "methods' grids")
    for each in chosen.values():
        _observation(i, len(each))
    import matplotlib

    free = [f"C{j}" for j in range(len(matplotlib.rcParams["axes.prop_cycle"])) if j != _ALERT]
    if len(chosen) > len(free):
        raise ValueError(
            f"methods must be at most the {len(free)} colors of the color cycle other than "
            f"C3, the alert, got {len(chosen)}"
        )
    ax = _axis(ax)
    colors = {name: _color(j) for j, name in zip(free, chosen, strict=False)}
    if grid.dim == 1:
        for row, (name, each) in enumerate(chosen.items()):
            _row(ax, each.grid, 0, each.mask[i, 0], row, colors[name])
        ax.set_yticks(range(len(chosen)), list(chosen))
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
            ax.fill([], [], facecolor=(color, FILL if regular else 1), edgecolor=color, label=name)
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
    if shape is None:
        return ax
    if np.shape(ax) != shape:
        raise ValueError(
            f"ax must be a {shape} array of axes for p = {shape[0]}, got {np.shape(ax)}"
        )
    return np.asarray(ax, dtype=object)


def _at_most_two(dim: int, name: str) -> None:
    if dim > 2:
        raise ValueError(f"{name} must have one or two dimensions to be drawn, got {dim}")


def _observation(i: int, n: int) -> None:
    if not 0 <= i < n:
        raise ValueError(f"i must index one of the {n} observations, got {i}")


def _names(ax: Any, names: tuple[str, ...] | None, p: int, axes: tuple[int, ...]) -> None:
    names = names or tuple(f"θ{j + 1}" for j in range(p))
    ax.set_xlabel(names[axes[0]])
    if len(axes) > 1:
        ax.set_ylabel(names[axes[1]])


def _levels(ax: Any, grid: "Grid", axis: int, masks: Any, labels: list[str]) -> None:
    for row, mask in enumerate(masks):
        _row(ax, grid, axis, mask, row, _color("C0"))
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
    _at_most_two(p, "report")
    ax = cast("Axes", _axis(ax))
    _names(ax, None, p, tuple(range(p)))
    if p == 1:
        order = np.argsort(report.theta[:, 0])
        theta = report.theta[order, 0]
        # a translucent band outlined in its solid color (DECISIONS #36)
        ax.fill_between(
            theta,
            report.lower[order],
            report.upper[order],
            facecolor=(_color("C0"), FILL),
            edgecolor=_color("C0"),
            linewidth=0.8,
            label="band",
        )
        ax.plot(theta, report.estimate[order], color=_color("C0"), label="estimate")
        ax.set_ylabel(label)
        ax.legend()
    else:
        points = ax.scatter(
            report.theta[:, 0], report.theta[:, 1], c=report.estimate, cmap=_sequential(ax)
        )
        ax.figure.colorbar(points, ax=ax, label=label)
    return ax


def _shade(ax: Any, grid: "Grid", axes: tuple[int, int], depth: Any, k: int) -> Any:
    # the cells shaded by depth, the number of levels whose set holds them; cells of no
    # set are left blank
    shaded = _image(ax, grid, axes, depth, blank=True, cmap=_sequential(ax), vmin=0, vmax=k)
    _outline(ax, grid, axes, depth, _color("C0"))
    return shaded


def _image(
    ax: Any, grid: "Grid", axes: tuple[int, int], values: Any, blank: bool = False, **kwargs: Any
) -> Any:
    # values on two axes: the cells of a regular grid, at their maximum over the other
    # axes; colored points otherwise; zeros left out when blank
    _names(ax, grid.names, grid.dim, axes)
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


def _color(name: str) -> Any:
    # a color of the current style, resolved now: a name such as "C0" would be looked up
    # when the figure is drawn, perhaps after the style's context has ended
    from matplotlib.colors import to_rgba

    return to_rgba(name)


def _sequential(ax: Any) -> Any:
    # from a region's tint over the axes' background to the frequentist color, so that a
    # deeper or more plausible cell is drawn stronger, and the lowest value stays visible
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    color, background = np.asarray(to_rgb(_color("C0"))), np.asarray(to_rgb(ax.get_facecolor()))
    tint = FILL * color + (1 - FILL) * background
    return LinearSegmentedColormap.from_list("frequentist", [tint, color])


def _outline(ax: Any, grid: "Grid", axes: tuple[int, int], values: Any, color: Any) -> None:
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


def _single(color: str) -> Any:
    from matplotlib.colors import ListedColormap

    return ListedColormap([color])
