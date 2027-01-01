from typing import TYPE_CHECKING, Any

import numpy as np

from fabulous._arrays import FloatArray
from fabulous._brand import FILL
from fabulous.plot._axes import _axis, _legend, _names, _once, _size
from fabulous.plot._colors import _theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fabulous.calibration import Calibrator

# the least value drawn as infinite: matplotlib overflows near the largest float64
_LARGE = 1e300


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
    TypeError
        For anything other than a `Calibrator`, such as a search of scikit-learn in place of its
        ``best_estimator_``.
    ValueError
        For more than one parameter of interest, where ``calibrator.coverage(theta, x, level)``
        shows the same pairs over θ.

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
    from fabulous.calibration._calibrator import check_calibrator

    check_calibrator(calibrator)
    level = calibrator.levels_ if level is None else level
    statistic, levels = calibrator._check_membership(level, "critical_values")
    inputs = calibrator._fitted.inputs
    if inputs.dim > 1:
        raise ValueError(
            f"the calibrator must have one parameter of interest to be drawn, got {inputs.dim}; "
            "calibrator.coverage(theta, x, level).plot() shows the same pairs over two"
        )
    theta, t, _ = calibrator._at_pairs(statistic, theta, x, False, rng, None)
    line = np.linspace(theta.min(), theta.max(), 401)
    curves = calibrator.critical_values(line[:, None], np.atleast_1d(levels))
    ax = _axis(ax)
    ranges = _flagged_ranges(calibrator)
    _draw(ax, theta[:, 0], t, line, curves, np.atleast_1d(levels), ranges)
    _names(ax, inputs.interest, 1, (0,))
    return ax


def _draw(
    ax: Any,
    theta: FloatArray,
    t: FloatArray,
    line: FloatArray,
    curves: FloatArray,
    levels: FloatArray,
    ranges: list[tuple[float, float]],
) -> None:
    # the statistics t (n,) at θ (n,), the critical values (k, L) along the increasing θ of
    # `line` (k,) and the flagged ranges of θ
    t, curves = (np.where(values < _LARGE, values, np.inf) for values in (t, curves))
    colors = _theme(ax)
    top = _statistic_limits(ax, t, curves)
    for start, stop in ranges:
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
    ax.scatter(theta[~above], t[~above], s=size, alpha=0.5, label="held-out statistic", **dots)
    if above.any():
        at_top = np.full(above.sum(), 0.955)
        ax.scatter(theta[above], at_top, s=14, marker="^", transform=fraction, **dots)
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
    for value, end in zip(levels, curves[-1], strict=True):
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
    ax.set_ylabel("statistic")
    # below the triangles
    _legend(ax, bbox_to_anchor=(0, 0, 1, 0.94))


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
