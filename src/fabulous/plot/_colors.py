from typing import Any

import numpy as np

from fabulous._brand import FILL, THEMES

# the colors of methods and of reports on one axis: the identity's other than the alert,
# which marks under-coverage alone (DECISIONS #39, #56)
_METHODS = ("frequentist", "bayes", "other")
# the opacity over the background of the nominal color in the middle of a coverage map: a
# region's, 0.3, is hard to see as points, and at 0.6 every color has a contrast of 3
_NEUTRAL = 0.6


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
