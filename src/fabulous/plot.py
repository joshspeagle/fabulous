"""Plots of confidence sets, p-values and diagnostics on matplotlib axes (spec §12)."""

import itertools
import re
import textwrap
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_parameters,
    as_rng,
    check_paired,
    miscoverage,
    warn_reuse,
)
from fabulous._brand import FILL, THEMES

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fabulous.calibration import Calibrator
    from fabulous.diagnostics import CoverageReport, ExpectedCoverageReport, PowerReport
    from fabulous.grid import Grid
    from fabulous.results import ConfidenceSets, PValues

__all__ = [
    "compare",
    "coverage",
    "critical_values",
    "expected_coverage",
    "pairs",
    "power",
    "pvalues",
    "sets",
    "style",
]


# the colors of methods and of reports on one axis: the identity's other than the alert,
# which marks under-coverage alone (DECISIONS #39, #56)
_METHODS = ("frequentist", "bayes", "other")
# the characters after which a name continues on a second line: about the height of a
# corner's panel at matplotlib's default size of text
_WRAP = 30
# half the height of a set's row, whose rows are one apart
_HALF = 0.4
# the opacity over the background of the nominal color in the middle of a coverage map: a
# region's, 0.3, is hard to see as points, and at 0.6 every color has a contrast of 3
_NEUTRAL = 0.6
# the least value drawn as infinite: a calibrator can give the largest float64 as a critical
# value, and the limits of an axis that holds it overflow
_LARGE = 1e300
# the legend's name of estimates with an interval at each point: Clopper-Pearson for
# coverage, Student's t for the volumes of power_exact
_INTERVAL = "estimate, 95% interval"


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


def sets(sets: "ConfidenceSets", i: int = 0, *, points: Any = None, ax: Any = None) -> Any:
    """Draw the sets of observation ``i`` at all their levels, nested.

    In one dimension, one row of intervals per level, the higher levels' wider sets
    lighter; in two, the grid's cells shaded by the number of levels whose set holds
    them, so inner sets are darker; for p > 2, a corner plot of the sets' projections onto
    each pair of axes and each axis, whose panels share their axes. The axes show the
    whole grid, and an empty set is marked as such. For sets that are small beside the grid,
    ``ax.set_xlim`` and ``ax.set_ylim`` on the axis returned zoom in.

    Parameters
    ----------
    sets : ConfidenceSets
    i : int, optional
        The observation.
    points : array_like, shape (m, p), optional
        Parameter values to mark, such as the true one: a line in one dimension, a cross in
        two.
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
    >>> ax = fab.plot.sets(fab.ConfidenceSets(mask, grid, [0.68, 0.95]), points=[[0.5]])
    """
    _observation(i, len(sets))
    grid, k = sets.grid, len(sets.levels)
    marked = None if points is None else as_parameters("points", points, dim=grid.dim)
    if grid.dim == 1:
        ax = _axis(ax)
        _levels(ax, grid, 0, sets.mask[i], sets.levels)
        _mark(ax, marked, (0,))
        return ax
    depth = sets.mask[i].sum(axis=0)
    if grid.dim == 2:
        ax = _axis(ax)
        shaded = _shade(ax, grid, (0, 1), depth, k)
        _mark(ax, marked, (0, 1))
        # a cell held by d levels of nested sets is in the set of the d-th largest level
        key = ax.figure.colorbar(shaded, ax=ax, label="level", ticks=range(1, k + 1))
        held = sorted(zip(sets.levels, sets.mask[i].any(axis=1), strict=True), reverse=True)
        key.set_ticklabels([_or_empty(f"{level:g}", some) for level, some in held])
        return ax
    p = grid.dim
    axes = _corner(ax, p)
    for low, high in itertools.combinations(range(p), 2):
        axes[low, high].set_axis_off()
        _shade(axes[high, low], grid, (low, high), depth, k)
        _mark(axes[high, low], marked, (low, high))
    for axis in range(p):
        _levels(axes[axis, axis], grid, axis, sets.mask[i], sets.levels)
        _mark(axes[axis, axis], marked, (axis,))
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
        ax.legend()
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
        ax.legend()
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
    ax.legend()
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
    names = {j: f"θ{j + 1}" for j in range(p)}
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
            label = _or_empty(_wrapped(name), chosen[name].mask[i, 0].any())
            ax.fill([], [], facecolor=(color, FILL if regular else 1), edgecolor=color, label=label)
    _mark(ax, marked, tuple(range(grid.dim)))
    if grid.dim == 2:
        _legend(ax)
    _names(ax, grid.names, grid.dim, tuple(range(grid.dim)))
    return ax


def critical_values(
    calibrator: "Calibrator",
    theta: Any,
    x: Any,
    *,
    level: Any = None,
    rng: np.random.Generator | int | None = None,
    ax: "Axes | None" = None,
) -> "Axes":
    """Draw the learned critical value over held-out statistics, for one parameter.

    The statistics tᵢ = λ(xᵢ; θᵢ) of held-out pairs are points over θᵢ, and the critical value
    ĉ_α(θ) is a curve at each level, named at its right end. At every θ a share α of the
    points should lie above the curve of level 1 − α. The ranges of θ in which `Calibrator.fit`
    found more of its own pairs above than exact critical values leave, at any level that it
    checked, are shaded in the alert color.

    The axis ends 5% above the 99.5% quantile of the statistics, or above the largest finite
    critical value when that is higher. At its top, triangles in the color of the points mark the
    statistics above it, infinite ones among them, and triangles in the color of the curve,
    above those, the θ whose critical value is infinite. Values of 1e300 and more count as
    infinite.

    Parameters
    ----------
    calibrator : Calibrator
        A fitted calibrator of one parameter of interest. With nuisance parameters under
        ``nuisance="max"``, its critical value is the maximum over their grid.
    theta : array_like, shape (n, 1)
        Held-out parameters, apart from the calibration pairs.
    x : array_like or tensor, shape (n, *event_shape)
        One observation simulated at each.
    level : float or sequence of float, optional
        The levels, as in `Calibrator.critical_values`; by default all the calibrator's.
    rng : numpy.random.Generator, int or None, optional
        The source of randomness of a randomized statistic.
    ax : matplotlib.axes.Axes, optional
        Where to draw; a new axis by default.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    ValueError
        For more than one parameter of interest, where `fabulous.coverage` of
        ``calibrator.contains(theta, x, level)`` shows the same pairs over θ.

    Warns
    -----
    DataReuseWarning
        When rows of ``theta`` are among the calibration parameters.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import fabulous as fab
    >>> model = fab.examples.Heteroscedastic()
    >>> theta = model.prior.sample(6000, rng=0)
    >>> x = model.simulate(theta, rng=1)
    >>> calibrator = fab.Calibrator(model.statistic(), levels=0.9, random_state=2)
    >>> calibrator = calibrator.fit(theta[:4000], x[:4000])
    >>> ax = fab.plot.critical_values(calibrator, theta[4000:], x[4000:])
    """
    from fabulous.calibration._inputs import evaluate

    calibrator._check_fitted()
    level = calibrator.levels_ if level is None else level
    statistic, levels = calibrator._check_membership(level, "critical_values")
    inputs = calibrator._fitted.inputs
    if inputs.dim > 1:
        raise ValueError(
            f"the calibrator must have one parameter of interest to be drawn, got {inputs.dim}; "
            "fabulous.coverage(calibrator.contains(theta, x, level), theta, level=level).plot() "
            "shows the same pairs over two"
        )
    theta, x = inputs.parameters(theta), inputs.observations(x)
    check_paired(theta, x)
    warn_reuse(calibrator._fitted.shared(theta), len(theta))
    t = evaluate(statistic.paired, theta, x, None, as_rng("rng", rng))
    line = np.linspace(theta.min(), theta.max(), 401)
    curves = calibrator.critical_values(line[:, None], np.atleast_1d(levels))
    t, curves = (np.where(values < _LARGE, values, np.inf) for values in (t, curves))
    ax = _axis(ax)
    colors = _theme(ax)
    top = _statistic_limits(ax, t, curves)
    for start, stop in _flagged_ranges(calibrator):
        ax.axvspan(
            start,
            stop,
            facecolor=(colors["alert"], FILL),
            edgecolor=colors["alert"],
            linewidth=0.8,
            zorder=0,
            label=_once(ax, "flagged by fit"),
        )
    # y in fractions of the axis, for the triangles at its top
    fraction, above = ax.get_xaxis_transform(), t > top
    dots: dict[str, Any] = {"color": colors["bayes"], "linewidths": 0, "rasterized": True}
    size = min(20.0, 1.5 * _size(ax, len(theta)))
    ax.scatter(theta[~above, 0], t[~above], s=size, alpha=0.5, label="held-out statistic", **dots)
    if above.any():
        at_top = np.full(above.sum(), 0.955)
        ax.scatter(theta[above, 0], at_top, s=14, marker="^", transform=fraction, **dots)
    # a gap in a curve where it is infinite, and one row of triangles for all the levels
    line_color, unbounded = colors["frequentist"], np.isinf(curves)
    drawn = ax.plot(line, np.where(unbounded, np.nan, curves), color=line_color, linewidth=2)
    drawn[0].set_label("critical value")
    infinite = line[unbounded.any(axis=1)]
    if infinite.size:
        at_top = np.full(len(infinite), 0.985)
        label = "infinite critical value"
        style = {"color": line_color, "markersize": 5, "transform": fraction, "label": label}
        ax.plot(infinite, at_top, "^", **style)
    # each level's name at the right end of its curve, those of infinite ends together
    ends: dict[float, list[str]] = {}
    for value, end in zip(np.atleast_1d(levels), curves[-1], strict=True):
        ends.setdefault(float(min(end, top)), []).append(f"{value:g}")
    for end, values in ends.items():
        ax.annotate(
            ", ".join(values),
            (line[-1], end),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=line_color,
            annotation_clip=False,
        )
    _names(ax, inputs.interest, 1, (0,))
    ax.set_ylabel("statistic")
    # below the triangles
    _legend(ax, bbox_to_anchor=(0, 0, 1, 0.94))
    return ax


def _axis(ax: "Axes | None") -> "Axes":
    # the given axis, or a new one, laid out so that long names are not cut
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.subplots(layout="tight")[1]


def _corner(ax: Any, p: int) -> Any:
    # the given (p, p) array of axes, or a new one whose panels share θⱼ across column j and
    # θᵢ up row i, apart from the diagonal, whose panels share what they draw over θᵢ
    if ax is None:
        import matplotlib.pyplot as plt

        # every panel keeps its tick labels, so the layout makes room for them
        size = (3 * p, 3 * p)
        axes = plt.subplots(p, p, figsize=size, squeeze=False, layout="constrained")[1]
        for i, j in np.ndindex(p, p):
            if i < p - 1:
                axes[i, j].sharex(axes[p - 1, j])
            first = (0, 0) if i == j else (i, int(i == 0))
            if first != (i, j):
                axes[i, j].sharey(axes[first])
        return axes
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
    ax.set_xlabel(_wrapped(names[axes[0]]))
    if len(axes) > 1:
        ax.set_ylabel(_wrapped(names[axes[1]]))


def _wrapped(name: str) -> str:
    # each line of the name on several, broken at spaces outside mathtext, which cannot span
    # lines
    whole = re.sub(r"\$[^$]*\$", lambda math: math[0].replace(" ", "\0"), name)
    lines = [
        textwrap.fill(line, _WRAP, break_long_words=False, break_on_hyphens=False)
        for line in whole.split("\n")
    ]
    return "\n".join(lines).replace("\0", " ")


def _legend(ax: Any, **kwargs: Any) -> None:
    # on a ground of its own, over data that fill the axis
    ax.legend(frameon=True, framealpha=0.85, edgecolor="none", **kwargs)


def _or_empty(name: str, some: Any) -> str:
    return name if some else f"{name} (empty)"


def _once(ax: Any, label: str) -> str | None:
    # a label for the legend, unless an earlier plot on the axis has it
    return None if label in ax.get_legend_handles_labels()[1] else label


def _mark(ax: Any, points: FloatArray | None, axes: tuple[int, ...]) -> None:
    # parameter values in the color of text, over a stroke of the background that sets them
    # apart from any shade of a set
    if points is None:
        return
    from matplotlib.patheffects import withStroke

    colors = _theme(ax)
    style = {"color": colors["ink"], "label": "marked value"}
    if len(axes) == 1:
        stroke = [withStroke(linewidth=3.5, foreground=colors["background"])]
        for value in np.unique(points[:, axes[0]]):
            ax.axvline(value, linewidth=1.5, path_effects=stroke, **style)
            style["label"] = "_nolegend_"
    else:
        stroke = [withStroke(linewidth=4, foreground=colors["background"])]
        ax.plot(
            *points[:, list(axes)].T,
            linestyle="none",
            marker="+",
            markersize=10,
            markeredgewidth=1.8,
            path_effects=stroke,
            **style,
        )


def _roles(ax: Any) -> dict[str, Any]:
    colors = _theme(ax)
    return {role: colors[role] for role in _METHODS}


def _color(roles: dict[str, Any], color: Any) -> Any:
    # a role's color by its name, or a color of matplotlib's
    from matplotlib.colors import to_rgba

    return to_rgba(roles.get(color, color) if isinstance(color, str) else color)


def _series(ax: Any, color: Any) -> Any:
    # the color given, or the first role's that no line on the axis has, so that several
    # reports on one axis differ
    from matplotlib.colors import to_rgba

    roles = _roles(ax)
    if color is not None:
        return _color(roles, color)
    used = {to_rgba(line.get_color()) for line in ax.lines}
    return next((c for c in roles.values() if c not in used), roles["frequentist"])


def _check_series(p: int, label: Any, color: Any) -> None:
    if p > 1 and not (label is None and color is None):
        raise ValueError(
            "label and color apply in one dimension; in two, colors show the values, so draw "
            "each on its own axis"
        )


def _levels(ax: Any, grid: "Grid", axis: int, masks: Any, levels: FloatArray) -> None:
    # each level's row in the shade of the 2-D cells as deep as its set: the number of
    # levels at or above it, so the widest set is the lightest and equal levels match;
    # outlined in the full color, which carries the contrast of the lightest (DECISIONS #56)
    depth = (levels[None, :] >= levels[:, None]).sum(axis=1)
    shades = _sequential(ax)(depth / len(levels))
    edge = _theme(ax)["frequentist"]
    for row, mask in enumerate(masks):
        _row(ax, grid, axis, mask, row, shades[row], edge)
    ax.set_yticks(range(len(masks)), [f"{level:g}" for level in levels])
    ax.set_ylabel("level")
    _names(ax, grid.names, grid.dim, (axis,))


def _row(
    ax: Any, grid: "Grid", axis: int, mask: Any, row: int, color: Any, edge: Any = None
) -> None:
    # a set projected onto one axis, at height row: the runs of its cells on a regular
    # grid, its points otherwise; outlined in edge, if given
    if grid.shape is None or grid.spacing is None:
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
        _empty(ax, (0.03, row), ax.get_yaxis_transform(), "left")
    _show(ax, np.column_stack([grid.bounds[axis], [row - _HALF, row + _HALF]]))


def _empty(ax: Any, at: tuple[float, float], transform: Any, ha: str) -> None:
    muted = _theme(ax)["muted"]
    ax.text(*at, "empty", transform=transform, ha=ha, va="center", color=muted)


def _show(ax: Any, box: FloatArray) -> None:
    # the axis holds the box, (2, 2), whatever is drawn in it: the whole grid shows whether
    # a set ends inside it
    ax.update_datalim(box)
    ax.autoscale_view()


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
            linewidth=0.8,
            label="band" if label is None else None,
        )
    ax.plot(theta, report.estimate[order], color=color, linewidth=1.2, label=label or "estimate")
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


def _size(ax: Any, n: int) -> float:
    # the area of a map's points, in points², that covers about a quarter of the axis, so
    # that a few θ show their color and thousands do not merge
    box = ax.get_window_extent()
    area = box.width * box.height * (72 / ax.figure.dpi) ** 2
    return float(np.clip(area / 4 / n, 5, 60))


def _statistic_limits(ax: Any, t: FloatArray, curves: FloatArray) -> float:
    # sets the axis of the statistics, from the least one to their 99.5% quantile or the
    # largest finite critical value, since a few statistics can be far above the rest;
    # returns its top
    finite, cutoffs = t[np.isfinite(t)], curves[np.isfinite(curves)]
    low = float(min(finite.min(initial=np.inf), cutoffs.min(initial=np.inf)))
    most = np.quantile(finite, 0.995) if finite.size else -np.inf
    high = float(max(most, cutoffs.max(initial=-np.inf)))
    if not low < high:
        # values all equal, or none finite, leave no range
        low, high = (low - 1, low + 1) if np.isfinite(low) else (0.0, 1.0)
    margin = 0.05 * (high - low)
    ax.set_ylim(low - margin, high + margin)
    return high + margin


def _flagged_ranges(calibrator: "Calibrator") -> list[tuple[float, float]]:
    # the union, as disjoint ranges of θ, of the neighborhoods that the misfit check flagged
    misfit = calibrator._misfit
    if misfit is None or not len(misfit.ranges):
        return []
    ranges = misfit.ranges[:, 0]
    low, high = ranges[np.argsort(ranges[:, 0])].T
    reached = np.maximum.accumulate(high)
    apart = np.flatnonzero(low[1:] > reached[:-1])
    starts, stops = low[np.r_[0, apart + 1]], reached[np.r_[apart, len(low) - 1]]
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def _shade(ax: Any, grid: "Grid", axes: tuple[int, int], depth: Any, k: int) -> Any:
    # the cells shaded by depth, the number of levels whose set holds them, one color per
    # depth 1..k centered on its integer so that a colorbar labels each; cells of no set
    # are left blank
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(_sequential(ax)(np.arange(1, k + 1) / k))
    norm = BoundaryNorm(np.arange(k + 1) + 0.5, k)
    shaded = _image(ax, grid, axes, depth, blank=True, cmap=cmap, norm=norm)
    _outline(ax, grid, axes, depth, _theme(ax)["frequentist"])
    if not depth.any():
        _empty(ax, (0.5, 0.5), ax.transAxes, "center")
    return shaded


def _image(
    ax: Any, grid: "Grid", axes: tuple[int, int], values: Any, blank: bool = False, **kwargs: Any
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


def _theme(ax: Any) -> dict[str, Any]:
    # the identity's colors, as RGBA, of the theme whose background is nearer, in RGB,
    # the one shown behind the axes, which takes its place: the axes' face over its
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
    colors = {role: to_rgba(color) for role, color in THEMES[name].items()}
    return colors | {"background": (*shown, 1.0)}


def _sequential(ax: Any, role: str = "frequentist") -> Any:
    # from a region's tint over the axes' background to the role's color, so that a
    # deeper or more plausible cell is drawn stronger, and the lowest value stays visible
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(role, [_tint(ax, role), _theme(ax)[role]])


def _diverging(ax: Any) -> Any:
    # from the alert, for under-coverage, through a tint of the nominal color to the
    # frequentist color
    from matplotlib.colors import LinearSegmentedColormap

    colors = _theme(ax)
    shades = [colors["alert"], _tint(ax, "nominal", _NEUTRAL), colors["frequentist"]]
    return LinearSegmentedColormap.from_list("coverage", shades)


def _tint(ax: Any, role: str, opacity: float = FILL) -> Any:
    # the role's color as a fill of the opacity, a region's by default, shows it over the
    # axes' background
    colors = _theme(ax)
    return opacity * np.array(colors[role]) + (1 - opacity) * np.array(colors["background"])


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
