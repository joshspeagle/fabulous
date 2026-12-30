from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from fabulous._arrays import BoolArray, FloatArray, miscoverage, symbols
from fabulous._brand import FILL
from fabulous.plot._axes import (
    _at_most_two,
    _axis,
    _corner,
    _legend,
    _names,
    _once,
    _show,
    _size,
    _wrapped,
)
from fabulous.plot._colors import _check_series, _diverging, _sequential, _series, _theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fabulous.diagnostics import CoverageReport, ExpectedCoverageReport, PowerReport

# the legend's name of estimates with an interval at each point: Clopper-Pearson for
# coverage, Student's t for the volumes of power_exact
_INTERVAL = "estimate, 95% interval"


def coverage(
    report: "CoverageReport",
    *,
    ax: "Axes | None" = None,
    label: str | None = None,
    color: Any = None,
) -> "Axes":
    """Draw estimated coverage with its uncertainty and the nominal level, for p ≤ 2.

    In one dimension:

    - a report of `fabulous.coverage`: the estimate as a curve over θ, with its band, and the
      fraction covered in each cell of ``report.bins`` as a point with its exact 95%
      Clopper–Pearson interval, over the part of the cell within the range of the report's θ;
    - a report of `fabulous.coverage_exact`: the fraction covered at each θ as a point with its
      exact interval, not joined to the others, and a few typographic points beside those of
      an earlier report at the same θ;
    - the estimates, of either kind, whose interval or band is below the nominal level, marked
      in the alert color.

    In two dimensions, the estimates as colored points. The nominal level 1 − α is neutral, and
    the colors run to the alert color at 1 − 2α, where the sets miss twice as often, and to
    the frequentist color at 1; below a level of 0.5 they run from 0 to twice the level.
    An estimate beyond the scale takes its last color. A ring marks each θ whose interval or
    band excludes the nominal level, on either side.

    Parameters
    ----------
    report : CoverageReport
    ax : matplotlib.axes.Axes, optional
        Where to draw; a new axis by default.
    label : str, optional
        In one dimension, the name in the legend.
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
    >>> import fabulous as fab
    >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.85, 0.6], [0.95, 0.8], 0.9)
    >>> ax = fab.plot.coverage(report)
    """
    ax = _report_axis(report, ax, label, color)
    if report.theta.shape[1] == 1:
        _coverage_line(ax, report, label, color)
        ax.set_ylabel("coverage")
        _legend(ax)
    else:
        _coverage_key(ax, [(_coverage_map(ax, report, report.theta), report)])
    return ax


def power(
    report: "PowerReport",
    *,
    ax: "Axes | None" = None,
    label: str | None = None,
    color: Any = None,
) -> "Axes":
    """Draw the expected set volume, with its uncertainty in one dimension, for p ≤ 2.

    A report of `fabulous.power` is a curve with its band, and one of `fabulous.power_exact`
    a point with its 95% interval at each θ, a few typographic points beside those of an
    earlier report at the same θ. In two dimensions the estimate is drawn as
    colored points, without its band or interval.

    Parameters
    ----------
    report : PowerReport
    ax : matplotlib.axes.Axes, optional
        Where to draw; a new axis by default.
    label : str, optional
        In one dimension, the name in the legend.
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
    >>> import fabulous as fab
    >>> report = fab.PowerReport([[0.0], [1.0]], [2.0, 3.0], [1.9, 2.8], [2.1, 3.2], 0.9)
    >>> ax = fab.plot.power(report)
    """
    ax = _report_axis(report, ax, label, color)
    if report.theta.shape[1] == 1:
        _estimate(ax, report, label, _series(ax, color))
        ax.set_ylabel("expected volume")
        _legend(ax)
    else:
        first, second = report.theta.T
        size = _size(ax, len(first))
        points = ax.scatter(first, second, c=report.estimate, cmap=_sequential(ax), s=size)
        ax.figure.colorbar(points, ax=ax, label="expected volume")
    return ax


def expected_coverage(
    report: "ExpectedCoverageReport",
    *,
    ax: "Axes | None" = None,
    label: str | None = None,
    color: Any = None,
) -> "Axes":
    """Draw the expected coverage against the nominal level, with its intervals.

    Each level's fraction covered is a point with its 95% Clopper–Pearson interval, over
    the diagonal on which coverage equals the nominal level; points whose interval lies
    wholly below it are marked in the alert color.

    Parameters
    ----------
    report : ExpectedCoverageReport
    ax : matplotlib.axes.Axes, optional
        Where to draw; a new axis by default.
    label : str, optional
        The name in the legend.
    color : color, optional
        ``"frequentist"``, ``"bayes"`` or ``"other"``, the identity's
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
    >>> import fabulous as fab
    >>> report = fab.ExpectedCoverageReport(
    ...     [0.68, 0.9], [0.7, 0.85], [0.66, 0.82], [0.74, 0.88], 500
    ... )
    >>> ax = fab.plot.expected_coverage(report)
    """
    ax = _axis(ax)
    nominal = _theme(ax)["nominal"]
    color = _series(ax, color)
    ax.plot([0, 1], [0, 1], color=nominal, linestyle="--", label=_once(ax, "nominal"))
    _bars(ax, report.levels, report, color, label or _INTERVAL)
    below = report._below()
    _alert(ax, report.levels[below], report.estimate[below])
    ax.set(
        xlim=(0, 1), ylim=(0, 1), xlabel="nominal level", ylabel="expected coverage", aspect="equal"
    )
    _legend(ax)
    return ax


def pairs(reports: "Sequence[CoverageReport | PowerReport]", *, ax: Any = None) -> Any:
    """Draw coverage and expected volume over the axes of θ as a corner of panels.

    Each report, made by `fabulous.coverage` or `fabulous.power` with ``axes``, goes in
    the panel its axes name. Coverage over one axis θᵢ is drawn on the diagonal and over
    (θᵢ, θⱼ) below it, each as `coverage` draws it, on one scale of colors centered on the
    nominal level. Expected volume over (θᵢ, θⱼ) is drawn above the diagonal, on one scale
    of colors for its panels. The panels of a new figure share the axis of each parameter.
    Panels without a report are hidden. A method that covers by being large shows its volume
    beside its coverage. Expected volume over one axis has no panel: draw it with `power`, on an
    axis below that of the coverage.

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
                f"axes to be drawn, got one over axes {report.axes}; report.plot() draws one over "
                "a single axis"
            )
        low, high = min(report.axes), max(report.axes)
        panel = (high, low) if coverage else (low, high)
        if panel in panels:
            raise ValueError(f"reports must hold one per panel, got two for axes {report.axes}")
        panels[panel] = report
    p = 1 + max(map(max, panels))
    grid = _corner(ax, p)
    volumes = [report.estimate for (i, j), report in panels.items() if i < j]
    # a report that names its axes names them in every panel
    names = dict(enumerate(symbols("θ", p)))
    for report in reports:
        if report.names is not None:
            names.update(zip(report.axes, report.names, strict=True))
    maps, volume = [], None
    limits = (
        {"vmin": min(map(np.min, volumes)), "vmax": max(map(np.max, volumes))} if volumes else {}
    )
    for (i, j), each in np.ndenumerate(grid):
        drawn = panels.get((i, j))
        if drawn is None:
            each.set_axis_off()
            continue
        if i == j:
            _coverage_line(each, drawn)
        else:
            theta = drawn.theta[:, [drawn.axes.index(j), drawn.axes.index(i)]]
            if i > j:
                maps.append((_coverage_map(each, drawn, theta), drawn))
            else:
                # volume has no role of its own: the other color sets it apart from the
                # coverage below the diagonal (DECISIONS #64)
                volume = each.scatter(
                    *theta.T,
                    c=drawn.estimate,
                    cmap=_sequential(each, "other"),
                    s=_size(each, len(theta)),
                    **limits,
                )
        each.set_xlabel(_wrapped(names[j]))
        each.set_ylabel("coverage" if i == j else _wrapped(names[i]))
    beside = list(grid.ravel())
    if maps:
        _coverage_key(beside, maps)
    if volume is not None:
        grid[0, 0].figure.colorbar(volume, ax=beside, label="expected volume", shrink=0.6)
    return grid


def _report_axis(
    report: "CoverageReport | PowerReport", ax: "Axes | None", label: Any, color: Any
) -> "Axes":
    p = report.theta.shape[1]
    _at_most_two(p, "report")
    _check_series(p, label, color)
    ax = _axis(ax)
    _names(ax, report._labels(), p, tuple(range(p)))
    return ax


def _estimate(
    ax: Any, report: "CoverageReport | PowerReport", label: str | None, color: Any
) -> Any:
    # a one-dimensional estimate over θ: points with their intervals where each θ has its
    # own; otherwise a curve in a translucent band outlined in its solid color, when it has
    # one (DECISIONS #36). Returns the transform that places its points
    if report._intervals:
        beside = _beside(ax, report.theta[:, 0])
        _bars(ax, report.theta[:, 0], report, color, label or _INTERVAL, transform=beside)
        return beside
    order = np.argsort(report.theta[:, 0])
    theta = report.theta[order, 0]
    if report.lower is not None and report.upper is not None:
        ax.fill_between(
            theta,
            report.lower[order],
            report.upper[order],
            facecolor=(color, FILL),
            edgecolor=color,
            linewidth=0.4,
            label="band" if label is None else None,
        )
    ax.plot(theta, report.estimate[order], color=color, linewidth=1.6, label=label or "estimate")
    return ax.transData


def _beside(ax: Any, at: FloatArray) -> Any:
    # the transform of the data, moved sideways by a few typographic points for each earlier
    # set of intervals at any of the same θ, to the right and to the left in turn, so that
    # none hides another
    from matplotlib.container import ErrorbarContainer
    from matplotlib.transforms import offset_copy

    earlier = [each.lines[0] for each in ax.containers if isinstance(each, ErrorbarContainer)]
    k = sum(line is not None and bool(np.isin(at, line.get_xdata()).any()) for line in earlier)
    side = 5 * ((k + 1) // 2) * (1 if k % 2 else -1)
    return offset_copy(ax.transData, ax.figure, x=side, units="points") if k else ax.transData


def _bars(
    ax: Any, at: FloatArray, values: Any, color: Any, label: str | None, **kwargs: Any
) -> None:
    # the estimates of a report, or of its bins, as points with their intervals
    error = [values.estimate - values.lower, values.upper - values.estimate]
    style = {"marker": "o", "linewidth": 1.2, "markersize": 4, "capsize": 2} | kwargs
    ax.errorbar(
        at, values.estimate, yerr=error, linestyle="none", color=color, label=label, **style
    )
    # which matplotlib leaves to the caller for points moved from their data
    _show(ax, np.array([[at.min(), values.lower.min()], [at.max(), values.upper.max()]]))


def _alert(ax: Any, at: FloatArray, estimate: FloatArray, size: float = 20, **kwargs: Any) -> None:
    # the estimates whose interval or band is below the nominal level
    if at.size:
        alert, label = _theme(ax)["alert"], _once(ax, "below nominal")
        ax.scatter(at, estimate, color=alert, s=size, zorder=3, label=label, **kwargs)


def _coverage_line(
    ax: Any, report: "CoverageReport", label: str | None = None, color: Any = None
) -> None:
    # a one-dimensional coverage with its cells, the nominal level, and what is below it
    color = _series(ax, color)
    transform = _estimate(ax, report, label, color)
    nominal = _theme(ax)["nominal"]
    ax.axhline(report.level, color=nominal, linestyle="--", label=_once(ax, "nominal"))
    below = report._below(0.0)
    # smaller on a curve, whose θ can be many
    size = 20 if report._intervals else 8
    _alert(ax, report.theta[below, 0], report.estimate[below], size, transform=transform)
    if report.bins is None:
        return
    # heavier than the curve, since these alone are exact. The outer cells have no outer edge,
    # and end where the report's θ do
    low, high = report.theta.min(), report.theta.max()
    edges = np.concatenate([[-np.inf], *report.bins.edges, [np.inf]]).clip(low, high)
    shown = (edges[:-1] < edges[1:]) & (report.bins.size > 0)
    if not shown.any():
        return
    cells = report.bins._replace(
        estimate=report.bins.estimate[shown],
        lower=report.bins.lower[shown],
        upper=report.bins.upper[shown],
    )
    center, half = (edges[:-1] + edges[1:])[shown] / 2, np.diff(edges)[shown] / 2
    name = "cell average, 95% interval" if label is None else None
    _bars(ax, center, cells, color, name, xerr=half, marker="s", linewidth=1.8, zorder=2.5)
    missed = cells.upper < report.level
    _alert(ax, center[missed], cells.estimate[missed])


def _coverage_map(ax: Any, report: "CoverageReport", theta: FloatArray) -> Any:
    # a two-dimensional coverage at θ (k, 2), colored on the fixed scale of its level, with a
    # ring where the interval or band excludes that level
    from matplotlib.colors import Normalize

    half = _span(report.level)
    norm = Normalize(report.level - half, report.level + half)
    size = _size(ax, len(theta))
    points = ax.scatter(*theta.T, c=report.estimate, cmap=_diverging(ax), norm=norm, s=size)
    ringed, ink = theta[_excluding(report)], _theme(ax)["ink"]
    # thinner around smaller points, so that rings do not hide their colors
    width = np.sqrt(size) / 7
    ax.scatter(*ringed.T, s=size, facecolors="none", edgecolors=ink, linewidths=width)
    return points


def _span(level: float) -> float:
    # the half width of a coverage map's scale: α, so that it runs from 1 − 2α, twice the
    # nominal miscoverage, to 1; or the level where that is smaller, so that it ends at 0
    return float(min(level, miscoverage(level)))


def _excluding(report: "CoverageReport") -> BoolArray:
    # the θ whose interval or band excludes the nominal level, on either side
    above = np.zeros(len(report.theta), dtype=bool)
    if report.lower is not None:
        above = report.lower > report.level
    return report._below(0.0) | above


def _coverage_key(ax: Any, maps: "list[tuple[Any, CoverageReport]]") -> None:
    # the color bar of coverage maps of one level, beside one axis or a corner of them, with
    # the nominal level marked, and what the rings are if there are any
    points, report = maps[0]
    level, half = report.level, _span(report.level)
    estimates = np.concatenate([each.estimate for _, each in maps])
    low, high = estimates.min() < level - half, estimates.max() > level + half
    extend = ("neither", "min", "max", "both")[low + 2 * high]
    label = "coverage"
    if any(_excluding(each).any() for _, each in maps):
        label += f"\n(ringed: {'interval' if report._intervals else 'band'} excludes nominal)"
    shrink = 1.0 if ax is points.axes else 0.6
    key = points.axes.figure.colorbar(points, ax=ax, label=label, extend=extend, shrink=shrink)
    ticks = level + half * np.array([-1, -0.5, 0, 0.5, 1])
    # three digits of the distance from 1, which tell the ticks apart at a level near 1
    digits = 3 + max(0, int(-np.log10(half)))
    labels = [f"{tick:.{digits}g}" for tick in ticks]
    labels[2] = f"{level:.{max(digits, 6)}g}, nominal"
    key.set_ticks(ticks, labels=labels)
    key.ax.axhline(level, color=_theme(points.axes)["nominal"], linewidth=1.5)
