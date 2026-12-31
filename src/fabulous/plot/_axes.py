import re
import textwrap
from typing import TYPE_CHECKING, Any

import numpy as np

from fabulous._arrays import FloatArray, symbols
from fabulous.plot._colors import _theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# the characters after which a name continues on a second line: about the height of a
# corner's panel at matplotlib's default size of text
_WRAP = 30


def _axis(ax: "Axes | None") -> "Axes":
    # the given axis, or a new one, laid out so that long names are not cut
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.subplots(layout="tight")[1]


def _corner(ax: Any, p: int, below: int = 0) -> Any:
    # the given (p, p) array of axes, or a new one whose panels share θⱼ across column j and
    # θᵢ up row i, apart from the diagonal, whose panels share what they draw over θᵢ. The
    # panels of the rows below, if any, share θⱼ and, in a row, what they draw over it
    if ax is None:
        import matplotlib.pyplot as plt

        # every panel keeps its tick labels, so the layout makes room for them
        size = (3 * p, 3 * (p + below))
        axes = plt.subplots(p + below, p, figsize=size, squeeze=False, layout="constrained")[1]
        for i, j in np.ndindex(axes.shape):
            if i != p - 1:
                axes[i, j].sharex(axes[p - 1, j])
            first = (0, 0) if i == j else (i, int(i == 0))
            if first != (i, j):
                axes[i, j].sharey(axes[first])
        return axes
    shape = (p + below, p)
    if np.shape(ax) != shape:
        raise ValueError(f"ax must be a {shape} array of axes for p = {p}, got {np.shape(ax)}")
    return np.asarray(ax, dtype=object)


def _at_most_two(dim: int, name: str) -> None:
    if dim > 2:
        raise ValueError(f"{name} must have one or two dimensions to be drawn, got {dim}")


def _observation(i: int, n: int) -> None:
    if not 0 <= i < n:
        raise ValueError(f"i must index one of the {n} observations, got {i}")


def _names(ax: Any, names: tuple[str, ...] | None, p: int, axes: tuple[int, ...]) -> None:
    names = names or symbols("θ", p)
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


def _show(ax: Any, box: FloatArray) -> None:
    # the axis holds the box, (2, 2), whatever is drawn in it: the whole grid shows whether
    # a set ends inside it
    ax.update_datalim(box)
    ax.autoscale_view()


def _size(ax: Any, n: int) -> float:
    # the area of a map's points, in points², that covers about a quarter of the axis, so
    # that a few θ show their color and thousands do not merge
    box = ax.get_window_extent()
    area = box.width * box.height * (72 / ax.figure.dpi) ** 2
    return float(np.clip(area / 4 / n, 5, 60))
