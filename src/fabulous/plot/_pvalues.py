import itertools
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats

from fabulous._arrays import (
    FloatArray,
    as_parameters,
    column_names,
    counted,
    miscoverage,
    positive_int,
)
from fabulous.plot._axes import _axis, _wrapped
from fabulous.plot._colors import _METHODS, _theme
from fabulous.plot._reports import _about_nominal, _difference, _legend_under

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# the nominal levels at which the p-values are compared with the uniform law
_LEVELS = np.arange(1, 100) / 100
# the identity's three colors in each of two styles of line, which are told apart in a legend
_STYLES = ("-", "-.")


def pvalues_at(
    pvalues: Any,
    theta: Any,
    *,
    regions: int = 3,
    name: str | None = None,
    ax: "Axes | None" = None,
) -> "Axes":
    """Draw p-values at the true θ of held-out pairs against the uniform law, by region of θ.

    The set of level 1 − α holds the true θᵢ when its p-value is above α. So in each region of
    θ, the share of p-values above α is the coverage of the sets at the level 1 − α, averaged
    over the pairs of the region. The plot shows that share minus 1 − α at the levels 0.01, 0.02,
    …, 0.99. Exact p-values of a continuous statistic are uniform on (0, 1) at every θ, and
    their curves stay near zero.

    The solid lines are a 95% band. When the p-values are uniform in every region, all the
    curves lie within it at all the levels at once in at least 95% of data sets. A curve below
    the band means that the sets cover below the nominal level there, and its points are marked
    in the alert color. Regions of different numbers of pairs have bands of their own, in other
    styles of line. A curve above the band means that the sets are larger than their level
    needs. The p-values of a discrete statistic are conservative, so their curves lie above zero
    for a valid method.

    Parameters
    ----------
    pvalues : array_like, shape (n,)
        The p-values p̂(xᵢ; θᵢ), as `Calibrator.pvalues_at` gives them, of pairs held out from the
        training and the calibration.
    theta : array_like, shape (n,) or (n, 1)
        The true values θᵢ of one parameter of the pairs.
    regions : int, optional
        The number of regions, from 1 to 6: ranges of the parameter that hold equal numbers of
        pairs. Pairs of equal θ stay in one region, so with repeated values the numbers can
        differ, and a value of a large share of the pairs can leave fewer regions.
    name : str, optional
        The name of the parameter, for the legend; by default that of the column of a data
        frame, or θ.
    ax : matplotlib.axes.Axes, optional
        Where to draw; a new axis by default.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    The band is that of Säilynoja, Bürkner and Vehtari (2022, Statistics and Computing 32, 32):
    at each level, the counts between two binomial quantiles of one tail probability, which is
    as large as the 95% at all levels together allows. It is narrow at levels near 0 and 1. With
    r regions, each has a band of confidence 1 − 0.05/r.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> theta = model.prior.sample(3000, rng=0)
    >>> x = model.simulate(theta, rng=1)
    >>> calibrator = fab.Calibrator(model.posterior, random_state=2).fit(theta[:2000], x[:2000])
    >>> pvalues = calibrator.pvalues_at(theta[2000:], x[2000:])
    >>> ax = fab.plot.pvalues_at(pvalues, theta[2000:])
    """
    from fabulous.diagnostics._regions import _BAND
    from fabulous.diagnostics._reports import _in_range

    names = column_names(theta) or ("θ",)
    theta = as_parameters("theta", theta)
    n, p = theta.shape
    if p > 1:
        raise ValueError(
            f"theta must hold one parameter, got {p} columns; pass one of them, theta[:, [j]], "
            "with its name as name="
        )
    column = theta[:, 0]
    pvalues = _in_range("pvalues", pvalues, n, 1.0)
    styles = list(itertools.product(_STYLES, _METHODS))
    if positive_int("regions", regions) > len(styles):
        raise ValueError(f"regions must be at most {len(styles)}, got {regions}")
    ax = _axis(ax)
    colors = _theme(ax)
    # by the middle rank of each value: equal counts, apart from equal θ, which stay together
    _, value, repeats = np.unique(column, return_inverse=True, return_counts=True)
    cells = (regions * (np.cumsum(repeats) - repeats / 2) // n)[value]
    held, counts = np.unique(cells, return_counts=True)
    sizes = counts.tolist()
    tails = {size: _tail(size, miscoverage(_BAND) / len(held)) for size in sorted(set(sizes))}
    # counts that differ by one, as equal shares of n pairs do, have one entry in the legend
    bands: list[dict[int, float]] = []
    for size, tail in tails.items():
        if bands and size <= min(bands[-1]) + 1:
            bands[-1][size] = tail
        else:
            bands.append({size: tail})
    for band in bands:
        _about_nominal(ax, band, counted(len(held), "region"))
    for cell, size, (line, role) in zip(held, sizes, styles, strict=False):
        inside = cells == cell
        covered = (pvalues[inside][:, None] > miscoverage(_LEVELS)).mean(axis=0)
        label = f"{_wrapped(name or names[0])} {_between(column[inside], float(np.ptp(column)))}"
        if len(bands) > 1:
            label += f", {counted(size, 'pair')}"
        style = {"color": colors[role], "linestyle": line, "label": label}
        _difference(ax, _LEVELS, covered, size, tails[size], under=True, **style)
    ax.set_ylabel("coverage − nominal")
    _legend_under(ax)
    return ax


def _between(values: FloatArray, spread: float) -> str:
    # the ends of a region of θ: to three digits of the spread of all θ, and two of the region's
    # width, and without decimals for integers
    ends = float(values.min()), float(values.max())
    largest = max(map(abs, ends))
    place = 2 - math.floor(math.log10(spread or largest or 1))
    if ends[0] < ends[1]:
        place = max(place, 1 - math.floor(math.log10(ends[1] - ends[0])))
    if largest == 0 or 1e-3 <= largest < 1e7:
        whole = (values == np.round(values)).all()
        form = f".{0 if whole else max(place, 0)}f"
    else:
        form = f".{max(place + math.floor(math.log10(largest)), 0)}e"
    # adding zero takes the sign from a rounded −0
    low, high = (f"{round(end, place) + 0.0:{form}}".replace("-", "−") for end in ends)
    return f"= {low}" if ends[0] == ends[1] else f"from {low} to {high}"


def _tail(n: int, miss: float) -> float:
    # the largest tail probability, to a relative precision of 1e-3, for which the numbers of n
    # uniform values below each of the K levels k/K all lie between their two binomial quantiles
    # of that tail, with probability at least 1 − miss. The union bound gives the first one
    low, high = np.log(miss / 2 / len(_LEVELS)), np.log(miss / 2)
    while high - low > 1e-3:
        middle = (low + high) / 2
        low, high = (middle, high) if _stay(n, np.exp(middle)) >= 1 - miss else (low, middle)
    return float(np.exp(low))


def _stay(n: int, tail: float) -> float:
    # the probability that all those numbers lie between their quantiles. Given their sum n, the
    # numbers of uniform values between adjacent levels are independent Poisson counts, so the
    # distribution over the possible numbers at one level gives that at the next by a convolution
    rate = n / (len(_LEVELS) + 1)
    step = stats.poisson.pmf(np.arange(stats.poisson.isf(1e-16, rate) + 1), rate)
    lower = stats.binom.ppf(tail, n, _LEVELS).astype(int)
    upper = stats.binom.isf(tail, n, _LEVELS).astype(int)
    held, start = np.ones(1), 0
    for least, most in zip(lower, upper, strict=True):
        held = np.convolve(held, step)[least - start : most - start + 1]
        start = least
    last = stats.poisson.pmf(n - start - np.arange(len(held)), rate)
    return float(held @ last / stats.poisson.pmf(n, n))
