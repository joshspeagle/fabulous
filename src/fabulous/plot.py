"""Plots of confidence sets, p-values and diagnostics on matplotlib axes (spec §12)."""

import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from fabulous._arrays import FloatArray
from fabulous._brand import FILL, THEMES

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fabulous.diagnostics import CoverageReport, ExpectedCoverageReport, PowerReport
    from fabulous.grid import Grid
    from fabulous.results import ConfidenceSets, PValues

__all__ = [
    "compare",
    "coverage",
    "expected_coverage",
    "pairs",
    "power",
    "pvalues",
    "sets",
    "style",
]


# compare's colors: the identity's other than the alert, which marks under-coverage
# alone (DECISIONS #39, #56)
_METHODS = ("frequentist", "bayes", "other")


def style(theme: str = "light") -> dict[str, Any]:
    """Return the matplotlib settings of fabulous's identity, for ``rc_context``.

    The background, text, axes and color cycle of the light or dark theme; fonts are
    left to the user's setup. The plots of this module draw in the identity's colors
    whatever the style, in the theme whose background is nearer the one behind the axes
    when a plot is called.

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

    In one dimension, one row of intervals per level, the higher levels' wider sets
    lighter; in two, the grid's cells shaded by the number of levels whose set holds
    them, so inner sets are darker; for p > 2, a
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
    if grid.dim == 1:
        ax = _axis(ax)
        _levels(ax, grid, 0, sets.mask[i], sets.levels)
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
    axes = _corner(ax, p)
    for low, high in itertools.combinations(range(p), 2):
        axes[low, high].set_axis_off()
        _shade(axes[high, low], grid, (low, high), depth, k)
    for axis in range(p):
        _levels(axes[axis, axis], grid, axis, sets.mask[i], sets.levels)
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
        ax.plot(grid.points[order, 0], values[order], color=_theme(ax)[0]["frequentist"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("p-value")
        _names(ax, grid.names, 1, (0,))
    else:
        image = _image(ax, grid, (0, 1), values, cmap=_sequential(ax), vmin=0, vmax=1)
        ax.figure.colorbar(image, ax=ax, label="p-value")
    return ax


def coverage(report: "CoverageReport", *, ax: "Axes | None" = None) -> "Axes":
    """Draw estimated coverage with its band and the nominal level, for p ≤ 2.

    In one dimension, the estimate against θ with its band, and the estimates whose upper
    band is below the nominal level marked in the alert color; in two, the estimate as
    colored points, with a ring in the alert color around those. A report without a band
    has no such marks.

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
        _nominal(ax, report)
        ax.legend()
    else:
        _ring(ax, report.theta[report._below(0.0)])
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


def expected_coverage(report: "ExpectedCoverageReport", *, ax: "Axes | None" = None) -> "Axes":
    """Draw the expected coverage against the nominal level, with its intervals.

    Each level's fraction covered is a point with its 95% Clopper–Pearson interval, over
    the diagonal on which coverage equals the nominal level; points whose interval lies
    wholly below it are drawn in the alert color.

    Parameters
    ----------
    report : ExpectedCoverageReport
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
    >>> ax = fab.plot.expected_coverage(report)
    """
    ax = _axis(ax)
    colors, _ = _theme(ax)
    ax.plot([0, 1], [0, 1], color=colors["nominal"], linestyle="--", label="nominal")
    below = report._below()
    for flag, color, label in (
        (~below, colors["frequentist"], "estimate"),
        (below, colors["alert"], "below nominal"),
    ):
        if flag.any():
            ax.errorbar(
                report.levels[flag],
                report.estimate[flag],
                yerr=[
                    report.estimate[flag] - report.lower[flag],
                    report.upper[flag] - report.estimate[flag],
                ],
                fmt="o",
                color=color,
                markersize=4,
                capsize=2,
                label=label,
            )
    ax.set(
        xlim=(0, 1), ylim=(0, 1), xlabel="nominal level", ylabel="expected coverage", aspect="equal"
    )
    ax.legend()
    return ax


def pairs(reports: "Sequence[CoverageReport | PowerReport]", *, ax: Any = None) -> Any:
    """Draw coverage and expected volume over the axes of θ as a corner of panels.

    Each report, made by `fabulous.coverage` or `fabulous.power` with ``axes``, goes in
    the panel its axes name. Coverage over one axis θᵢ is drawn on the diagonal, with its
    band, the nominal level and the estimates whose band is below it in the alert color.
    Coverage over (θᵢ, θⱼ) is drawn below the diagonal and expected volume over them
    above it, as points colored on one scale per quantity shared by its panels, with a
    ring in the alert color around under-covering points. Panels without a report are
    hidden. A method that covers by being large shows its volume beside its coverage.

    Parameters
    ----------
    reports : sequence of CoverageReport and PowerReport
        Coverage over one or two axes and expected volume over two, at one nominal level,
        one report per panel.
    ax : (p, p) array of matplotlib.axes.Axes, optional
        Where to draw, with p one more than the largest axis named; a new figure by
        default.

    Returns
    -------
    ndarray of matplotlib.axes.Axes, shape (p, p)

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(500, 3))
    >>> covered = rng.uniform(size=500) < 0.9
    >>> reports = [
    ...     fab.coverage(covered, theta, level=0.9, axes=axes, n_boot=39, rng=1)
    ...     for axes in [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    ... ]
    >>> fab.plot.pairs(reports).shape
    (3, 3)
    """
    from fabulous.diagnostics import CoverageReport, PowerReport

    if isinstance(reports, CoverageReport | PowerReport):
        raise TypeError("reports must be a sequence of reports, got one report")
    reports = list(reports)
    if not reports:
        raise ValueError("reports must hold at least one report")
    for report in reports:
        if not isinstance(report, CoverageReport | PowerReport):
            raise TypeError(
                f"reports must hold CoverageReport and PowerReport, got {type(report).__name__}"
            )
    levels = sorted({report.level for report in reports})
    if len(levels) > 1:
        raise ValueError(f"reports must be of one level, got levels {levels}")
    panels: dict[tuple[int, int], Any] = {}
    for report in reports:
        coverage = isinstance(report, CoverageReport)
        sizes = (1, 2) if coverage else (2,)
        if len(report.axes) not in sizes:
            raise ValueError(
                f"a {type(report).__name__} must be over {' or '.join(map(str, sizes))} "
                f"axes to be drawn, got one over axes {report.axes}"
            )
        low, high = min(report.axes), max(report.axes)
        panel = (high, low) if coverage else (low, high)
        if panel in panels:
            raise ValueError(f"reports must hold one per panel, got two for axes {report.axes}")
        panels[panel] = report
    p = 1 + max(map(max, panels))
    grid = _corner(ax, p)
    # coverage in the frequentist color; volume, which has no role of its own, in the
    # other color, so that the two triangles read apart (DECISIONS #64)
    # keyed by whether a report is a coverage
    kinds = {
        True: ("coverage", _sequential(grid[0, 0])),
        False: ("expected volume", _sequential(grid[0, 0], "other")),
    }
    limits: dict[bool, tuple[float, float]] = {}
    for (i, j), shown in panels.items():
        if i != j:
            kind = isinstance(shown, CoverageReport)
            bottom, top = limits.get(kind, (np.inf, -np.inf))
            limits[kind] = min(bottom, shown.estimate.min()), max(top, shown.estimate.max())
    # a report that names its axes names them in every panel
    names = {j: f"θ{j + 1}" for j in range(p)}
    for report in reports:
        if report.names is not None:
            names.update(zip(report.axes, report.names, strict=True))
    keys = {}
    for (i, j), each in np.ndenumerate(grid):
        drawn = panels.get((i, j))
        if drawn is None:
            each.set_axis_off()
            continue
        if i == j:
            _curve(each, drawn)
            _nominal(each, drawn)
        else:
            columns = [drawn.axes.index(j), drawn.axes.index(i)]
            theta = drawn.theta[:, columns]
            kind = isinstance(drawn, CoverageReport)
            label, cmap = kinds[kind]
            vmin, vmax = limits[kind]
            keys[label] = each.scatter(
                *theta.T, c=drawn.estimate, cmap=cmap, vmin=vmin, vmax=vmax, s=12
            )
            if kind:
                _ring(each, theta[drawn._below(0.0)])
        each.set_xlabel(names[j])
        each.set_ylabel("coverage" if i == j else names[i])
    figure = grid[0, 0].figure
    for label, points in keys.items():
        figure.colorbar(points, ax=list(grid.ravel()), label=label, shrink=0.6)
    return grid


def compare(
    methods: Mapping[str, "ConfidenceSets"],
    i: int = 0,
    *,
    level: float | None = None,
    ax: "Axes | None" = None,
) -> "Axes":
    """Draw the sets of several region methods for observation ``i`` at one level, p ≤ 2.

    In one dimension, one row of intervals per method, named on the axis; in two, each
    method's set as the outline of its cells on a regular grid, or its points otherwise,
    for at most three methods, in the identity's frequentist, Bayes and third colors.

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
    if grid.dim == 2 and len(chosen) > len(_METHODS):
        raise ValueError(
            f"methods must be at most {len(_METHODS)} in two dimensions, one per color of "
            f"the identity other than the alert, got {len(chosen)}; compare more in one "
            "dimension, where each row is named, or over several plots"
        )
    ax = _axis(ax)
    theme, _ = _theme(ax)
    # in one dimension the rows are named, so their colors may repeat
    colors = {name: theme[_METHODS[j % len(_METHODS)]] for j, name in enumerate(chosen)}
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


def _axis(ax: "Axes | None") -> "Axes":
    # the given axis, or a new one
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.subplots()[1]


def _corner(ax: Any, p: int) -> Any:
    # the given (p, p) array of axes, or a new one
    if ax is None:
        import matplotlib.pyplot as plt

        # every panel keeps its tick labels, so the layout makes room for them
        size = (3 * p, 3 * p)
        return plt.subplots(p, p, figsize=size, squeeze=False, layout="constrained")[1]
    if np.shape(ax) != (p, p):
        raise ValueError(f"ax must be a {(p, p)} array of axes for p = {p}, got {np.shape(ax)}")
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


def _levels(ax: Any, grid: "Grid", axis: int, masks: Any, levels: FloatArray) -> None:
    # each level's row in the shade of the 2-D cells as deep as its set: the number of
    # levels at or above it, so the widest set is the lightest and equal levels match;
    # outlined in the full color, which carries the contrast of the lightest (DECISIONS #56)
    depth = (levels[None, :] >= levels[:, None]).sum(axis=1)
    shades = _sequential(ax)(depth / len(levels))
    edge = _theme(ax)[0]["frequentist"]
    for row, mask in enumerate(masks):
        _row(ax, grid, axis, mask, row, shades[row], edge)
    ax.set_yticks(range(len(masks)), [f"{level:g}" for level in levels])
    _names(ax, grid.names, grid.dim, (axis,))


def _row(
    ax: Any, grid: "Grid", axis: int, mask: Any, row: int, color: Any, edge: Any = None
) -> None:
    # a set projected onto one axis, at height row: the runs of its cells on a regular
    # grid, its points otherwise; outlined in edge, if given
    if grid.shape is None or grid.spacing is None:
        x = grid.points[mask, axis]
        ax.scatter(x, np.full(len(x), row), color=color, s=4, edgecolors=edge, linewidths=0.3)
        return
    inside = _project(grid.shape, mask, (axis,)).astype(int)
    steps = np.diff(np.concatenate([[0], inside, [0]]))
    starts, stops = np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)
    edges = _edges(grid, axis)
    bars = list(zip(edges[starts], edges[stops] - edges[starts], strict=True))
    ax.broken_barh(bars, (row - 0.4, 0.8), facecolor=color, edgecolor=edge, linewidth=0.8)


def _band(report: "CoverageReport | PowerReport", ax: "Axes | None", label: str) -> "Axes":
    p = report.theta.shape[1]
    _at_most_two(p, "report")
    ax = _axis(ax)
    _names(ax, report._labels(), p, tuple(range(p)))
    if p == 1:
        _curve(ax, report)
        ax.set_ylabel(label)
        ax.legend()
    else:
        points = ax.scatter(
            report.theta[:, 0], report.theta[:, 1], c=report.estimate, cmap=_sequential(ax)
        )
        ax.figure.colorbar(points, ax=ax, label=label)
    return ax


def _curve(ax: Any, report: "CoverageReport | PowerReport") -> None:
    # a one-dimensional estimate over θ, in a translucent band outlined in its solid color
    # when it has one (DECISIONS #36)
    order = np.argsort(report.theta[:, 0])
    theta = report.theta[order, 0]
    color = _theme(ax)[0]["frequentist"]
    if report.lower is not None and report.upper is not None:
        ax.fill_between(
            theta,
            report.lower[order],
            report.upper[order],
            facecolor=(color, FILL),
            edgecolor=color,
            linewidth=0.8,
            label="band",
        )
    ax.plot(theta, report.estimate[order], color=color, label="estimate")


def _nominal(ax: Any, report: "CoverageReport") -> None:
    # the nominal level of a one-dimensional coverage, and the estimates below it in the
    # alert color
    colors, _ = _theme(ax)
    ax.axhline(report.level, color=colors["nominal"], linestyle="--", label="nominal")
    below = report._below(0.0)
    if below.any():
        theta, estimate = report.theta[below, 0], report.estimate[below]
        ax.scatter(theta, estimate, color=colors["alert"], s=16, zorder=3, label="below nominal")


def _ring(ax: Any, points: FloatArray) -> None:
    # a ring in the alert color around each under-covering point of a two-dimensional map
    ax.scatter(*points.T, facecolors="none", edgecolors=_theme(ax)[0]["alert"], s=80)


def _shade(ax: Any, grid: "Grid", axes: tuple[int, int], depth: Any, k: int) -> Any:
    # the cells shaded by depth, the number of levels whose set holds them, one color per
    # depth 1..k centered on its integer so that a colorbar labels each; cells of no set
    # are left blank
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(_sequential(ax)(np.arange(1, k + 1) / k))
    norm = BoundaryNorm(np.arange(k + 1) + 0.5, k)
    shaded = _image(ax, grid, axes, depth, blank=True, cmap=cmap, norm=norm)
    _outline(ax, grid, axes, depth, _theme(ax)[0]["frequentist"])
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


def _theme(ax: Any) -> tuple[dict[str, Any], FloatArray]:
    # the identity's colors, as RGBA, of the theme whose background is nearer, in RGB,
    # the one shown behind the axes, and that background: the axes' face over its
    # figure's, over the root figure's, over white (DECISIONS #56). Read when a plot is
    # called, so a background changed later keeps the colors chosen then
    from matplotlib.colors import to_rgba

    layers = [ax.get_facecolor(), ax.figure.get_facecolor()]
    if ax.figure.figure is not ax.figure:
        layers.append(ax.figure.figure.get_facecolor())
    shown = np.ones(3)
    for layer in reversed(layers):
        *rgb, alpha = to_rgba(layer)
        shown = alpha * np.asarray(rgb) + (1 - alpha) * shown
    name = min(
        THEMES,
        key=lambda name: np.sum((np.asarray(to_rgba(THEMES[name]["background"])[:3]) - shown) ** 2),
    )
    return {role: to_rgba(color) for role, color in THEMES[name].items()}, shown


def _sequential(ax: Any, role: str = "frequentist") -> Any:
    # from a region's tint over the axes' background to the role's color, so that a
    # deeper or more plausible cell is drawn stronger, and the lowest value stays visible
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    colors, background = _theme(ax)
    color = np.asarray(to_rgb(colors[role]))
    tint = FILL * color + (1 - FILL) * background
    return LinearSegmentedColormap.from_list(role, [tint, color])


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


def _single(color: Any) -> Any:
    from matplotlib.colors import ListedColormap

    return ListedColormap([color])
