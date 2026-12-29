from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_levels,
    as_parameters,
    as_rng,
    positive_int,
    warn_reuse,
)
from fabulous.calibration.backends import _BOOSTING
from fabulous.diagnostics._regions import (
    _BAND,
    _as_level,
    _clopper_pearson,
    _indicators,
    _inside,
    _single,
)
from fabulous.diagnostics._reports import (
    CoverageBins,
    CoverageReport,
    ExpectedCoverageReport,
    PowerReport,
    _per_point,
)
from fabulous.grid import _as_grid
from fabulous.results import ConfidenceSets


def coverage(
    sets_or_indicators: ConfidenceSets | Any,
    theta: Any,
    *,
    grid: Any = None,
    level: float | None = None,
    n_boot: int = 100,
    bins: int = 10,
    axes: Any = None,
    rng: np.random.Generator | int | None = None,
) -> CoverageReport:
    """Estimate the coverage C(θ) of any region method from held-out pairs (θᵢ, xᵢ).

    The indicators Zᵢ = 1{θᵢ ∈ R(xᵢ)} are those of fabulous sets, decided at θᵢ itself
    and never at the nearest grid point, or given by any method (credible regions,
    conformal sets). C(θ) = P(Z = 1 ∣ θ) is estimated by a gradient-boosted classifier of
    Z on θ, with bands from a nonparametric bootstrap of that fit: they show how much the
    fit moves with the data, and are not confidence bands for C(θ), since a smoothing
    learner is biased where C(θ) changes quickly. Beside them, binned Clopper–Pearson
    intervals on quantile cells of θ are exact for the average of C(θ) over each cell.

    With ``axes``, the fit and the cells use those columns of θ alone, and estimate
    C(θ_A) = P(Z = 1 ∣ θ_A), the coverage averaged over the other columns under the
    held-out pairs' distribution of θ: a view of p > 2 parameters in one or two
    dimensions, in which a local deficit along the averaged columns can be diluted. With
    indicators the fit equals that on ``theta[:, axes]``; with sets, membership is still
    decided at the full θᵢ; either way the report keeps ``axes`` to name its columns.

    Parameters
    ----------
    sets_or_indicators : ConfidenceSets or array_like of bool, shape (n,)
        Sets of the n held-out observations, or their indicators.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
        Where to report C(θ); by default at ``theta``, or its ``axes`` columns.
    level : float, optional
        The nominal level: required for indicators, and for sets of several levels, among
        their levels.
    n_boot : int, optional
        The number of bootstrap refits of the classifier.
    bins : int, optional
        The most cells of the binned estimate: ⌊bins^(1/d)⌋ per axis, cut at quantiles,
        with d the number of columns fitted.
    axes : sequence of int, optional
        Distinct columns of θ to estimate coverage over; all of them by default.
    rng : numpy.random.Generator, int or None, optional
        The source of the bootstrap draws, the classifier's seed, and the randomness of a
        randomized statistic.

    Returns
    -------
    CoverageReport

    Warns
    -----
    DataReuseWarning
        For sets from a calibrator, when rows of ``theta`` are among its calibration
        parameters, with their count: coverage on calibration data is optimistic.

    Notes
    -----
    Costs ``n_boot + 1`` classifier fits on n points.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(2000, 1))
    >>> covered = rng.uniform(size=2000) < 0.9
    >>> report = fab.coverage(covered, theta, grid=[[0.0]], level=0.9, n_boot=20, rng=1)
    >>> bool(abs(report.estimate[0] - 0.9) < 0.05)
    True
    """
    generator = as_rng("rng", rng)
    theta_array = as_parameters("theta", theta)
    level = _as_level(level)
    n_boot, bins = positive_int("n_boot", n_boot), positive_int("bins", bins)
    columns = _columns(axes, theta_array.shape[1])
    fitted = theta_array[:, columns]
    points = _points(grid, fitted)
    indicators, level = _inside(sets_or_indicators, theta_array, level, generator)
    if isinstance(sets_or_indicators, ConfidenceSets):
        _warn_reuse(sets_or_indicators, theta_array)
    estimate, lower, upper = _bands(fitted, indicators, points, n_boot, generator, _probability)
    binned = _binned(fitted, indicators, bins)
    return CoverageReport(points, estimate, lower, upper, level, binned, axes=columns)


def expected_coverage(
    sets_or_indicators: ConfidenceSets | Any,
    theta: Any,
    *,
    levels: Any = None,
    rng: np.random.Generator | int | None = None,
) -> ExpectedCoverageReport:
    """Estimate the expected coverage of any region method at each of its nominal levels.

    The expected coverage at level 1 − α is E_θ[C(θ)] = P(θ ∈ R(X)), the coverage C(θ)
    averaged over the held-out pairs' distribution of θ: the expected coverage that
    Hermans et al. (arXiv:2110.06581, Definition 2.1) define for highest posterior
    density regions, for any region method. Its estimate is the fraction of the pairs
    whose region covers θᵢ, with a two-sided 95% Clopper–Pearson interval at each level.
    The indicators are those of fabulous sets, decided at θᵢ itself, or given by any
    method (credible regions, conformal sets) at each level. A method that passes this
    check can still under-cover at some θ: `coverage` estimates C(θ) itself.

    Parameters
    ----------
    sets_or_indicators : ConfidenceSets or array_like of bool, shape (n, L) or (n,)
        Sets of the n held-out observations, at all their levels, or the indicators
        1{θᵢ ∈ R(xᵢ)} at L levels; shape (n,) for one level.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    levels : float or array_like, shape (L,), optional
        The nominal levels of the indicators' columns, required with indicators; sets
        carry their own.
    rng : numpy.random.Generator, int or None, optional
        The randomness of a randomized statistic.

    Returns
    -------
    ExpectedCoverageReport

    Warns
    -----
    DataReuseWarning
        For sets from a calibrator, when rows of ``theta`` are among its calibration
        parameters, with their count.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> levels = np.array([0.5, 0.9])
    >>> covered = np.arange(1000)[:, None] < 1000 * levels  # 500 and 900 of 1,000
    >>> report = fab.expected_coverage(covered, np.zeros((1000, 1)), levels=levels)
    >>> report.estimate
    array([0.5, 0.9])
    """
    theta_array = as_parameters("theta", theta)
    n = len(theta_array)
    if isinstance(sets_or_indicators, ConfidenceSets):
        if levels is not None:
            raise ValueError("levels applies to indicators; sets carry their own levels")
        indicators = sets_or_indicators.contains(theta_array, rng=as_rng("rng", rng))
        _warn_reuse(sets_or_indicators, theta_array)
        nominal = sets_or_indicators.levels
    else:
        if levels is None:
            raise ValueError("levels is required with indicators: their columns' nominal levels")
        nominal = np.atleast_1d(as_levels("levels", levels))
        # one level's indicators may come as a vector
        one = np.ndim(sets_or_indicators) == 1 and len(nominal) == 1
        indicators = _indicators(sets_or_indicators, (n,) if one else (n, len(nominal)))
        indicators = indicators.reshape(n, -1)
    hits = indicators.sum(axis=0)
    lower, upper = _clopper_pearson(hits, n)
    return ExpectedCoverageReport(nominal, hits / n, lower, upper, n)


def power(
    sets_or_volumes: ConfidenceSets | Any,
    theta: Any,
    *,
    grid: Any = None,
    level: float | None = None,
    n_boot: int = 100,
    axes: Any = None,
    rng: np.random.Generator | int | None = None,
) -> PowerReport:
    """Estimate the expected volume V(θ) of any region method's sets from held-out pairs.

    The volumes |R(xᵢ)| are those of fabulous sets (`ConfidenceSets.volume`) or given by
    any method. V(θ) = E[|R(X)| ∣ θ] is estimated by a gradient-boosted regression of the
    volumes on the true θᵢ, with bands from a nonparametric bootstrap of that fit, which
    show how much the fit moves with the data and are not confidence bands for V(θ).
    With ``axes``, the regression is on those columns of θ alone, as in `coverage`.

    Parameters
    ----------
    sets_or_volumes : ConfidenceSets or array_like of float, shape (n,)
        Sets of the n held-out observations, or their volumes.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
        Where to report V(θ); by default at ``theta``, or its ``axes`` columns.
    level : float, optional
        The nominal level: required for volumes, and for sets of several levels, among
        their levels.
    n_boot : int, optional
        The number of bootstrap refits of the regression.
    axes : sequence of int, optional
        Distinct columns of θ to estimate the volume over; all of them by default.
    rng : numpy.random.Generator, int or None, optional
        The source of the bootstrap draws and the regression's seed.

    Returns
    -------
    PowerReport

    Warns
    -----
    DataReuseWarning
        For sets from a calibrator, when rows of ``theta`` are among its calibration
        parameters, with their count.

    Notes
    -----
    Costs ``n_boot + 1`` regression fits on n points.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(2000, 1))
    >>> volumes = 2 + theta[:, 0] ** 2 + rng.normal(scale=0.1, size=2000)
    >>> report = fab.power(volumes, theta, grid=[[0.0]], level=0.9, n_boot=20, rng=1)
    >>> bool(abs(report.estimate[0] - 2.0) < 0.1)
    True
    """
    generator = as_rng("rng", rng)
    theta_array = as_parameters("theta", theta)
    level, n_boot = _as_level(level), positive_int("n_boot", n_boot)
    columns = _columns(axes, theta_array.shape[1])
    fitted = theta_array[:, columns]
    points = _points(grid, fitted)
    if isinstance(sets_or_volumes, ConfidenceSets):
        sets = _single(sets_or_volumes, theta_array, level)
        volumes, level = sets.volume[:, 0], float(sets.levels[0])
        _warn_reuse(sets_or_volumes, theta_array)
    else:
        if level is None:
            raise ValueError("level is required with volumes: the regions' nominal level")
        volumes = _per_point("volumes", sets_or_volumes, len(theta_array))
        bad = np.flatnonzero(~(volumes >= 0) | ~np.isfinite(volumes))
        if bad.size:
            raise ValueError(
                f"volumes must be finite and nonnegative, got {volumes[bad[:5]].tolist()} at "
                f"rows {bad[:5].tolist()}"
            )
    estimate, lower, upper = _bands(fitted, volumes, points, n_boot, generator, _mean)
    return PowerReport(points, estimate, lower, upper, level, axes=columns)


def _columns(axes: Any, p: int) -> tuple[int, ...]:
    # the columns of θ to fit on: all, or distinct integers in [0, p)
    if axes is None:
        return tuple(range(p))
    array = np.asarray(axes)
    if array.ndim != 1 or array.size == 0 or not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"axes must be a nonempty sequence of integers, got {axes!r}")
    if len(np.unique(array)) != len(array) or not ((array >= 0) & (array < p)).all():
        raise ValueError(f"axes must be distinct columns of theta, in [0, {p}), got {axes!r}")
    return tuple(int(j) for j in array)


def _points(grid: Any, theta: FloatArray) -> FloatArray:
    # where to report: the grid's points, one column per fitted axis, or θ itself
    if grid is None:
        return theta
    points = _as_grid("grid", grid).points
    if points.ndim == 2 and points.shape[1] != theta.shape[1]:
        raise ValueError(
            f"grid must have shape (n, {theta.shape[1]}), one column per column of theta "
            f"fitted (all, or those of axes), got shape {points.shape}"
        )
    return as_parameters("grid", points)


def _warn_reuse(sets: ConfidenceSets, theta: FloatArray) -> None:
    if sets._membership is not None:
        warn_reuse(sets._membership.shared(theta), len(theta))


def _bands(
    theta: FloatArray,
    values: Any,
    points: FloatArray,
    n_boot: int,
    rng: np.random.Generator,
    smooth: Callable[..., tuple[FloatArray, int | None]],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    # the smoothed estimate at the points and its central bootstrap band; each refit runs
    # the estimate's boosting iterations, since a resample's held-out rows would repeat
    # its training rows and early stopping would regularize the refits unlike the estimate
    estimate, iterations = smooth(theta, values, points, rng, None)
    draws = rng.integers(len(theta), size=(n_boot, len(theta)))
    boot = np.array([smooth(theta[i], values[i], points, rng, iterations)[0] for i in draws])
    lower, upper = np.quantile(boot, [(1 - _BAND) / 2, (1 + _BAND) / 2], axis=0)
    return estimate, lower, upper


def _probability(
    theta: FloatArray,
    indicators: BoolArray,
    points: FloatArray,
    rng: np.random.Generator,
    iterations: int | None,
) -> tuple[FloatArray, int | None]:
    # P(Z = 1 | θ) at the points and the iterations the fit used; indicators of one class
    # have their fraction everywhere, and the stratified held-out tenth of early stopping
    # needs two of each class
    n, covered = len(indicators), int(indicators.sum())
    if covered in (0, n):
        return np.full(len(points), float(indicators[0])), iterations
    options = _options(n, rng, iterations, stoppable=min(covered, n - covered) >= 2)
    model = HistGradientBoostingClassifier(**options).fit(theta, indicators)
    return np.asarray(model.predict_proba(points)[:, 1], np.float64), int(model.n_iter_)


def _mean(
    theta: FloatArray,
    volumes: FloatArray,
    points: FloatArray,
    rng: np.random.Generator,
    iterations: int | None,
) -> tuple[FloatArray, int | None]:
    # E[|R(X)| | θ] at the points, by squared error, and the iterations the fit used
    model = HistGradientBoostingRegressor(**_options(len(volumes), rng, iterations))
    model.fit(theta, volumes)
    return np.asarray(model.predict(points), np.float64), int(model.n_iter_)


def _options(
    n: int, rng: np.random.Generator, iterations: int | None, stoppable: bool = True
) -> dict[str, Any]:
    # the §7.6 setting, seeded: `iterations` fixed, or found by early stopping on a held-out
    # tenth when it has two rows and the caller's sample allows it
    options: dict[str, Any] = {**_BOOSTING, "random_state": int(rng.integers(2**32))}
    if iterations is not None:
        options.update(early_stopping=False, max_iter=iterations)
    elif not stoppable or np.ceil(_BOOSTING["validation_fraction"] * n) < 2:
        options["early_stopping"] = False
    return options


def _binned(theta: FloatArray, indicators: BoolArray, bins: int) -> CoverageBins:
    # cells cut at quantiles of each axis, at most `bins` of them, the fraction covered in
    # each, and its Clopper–Pearson interval
    per_axis = int(np.floor(bins ** (1 / theta.shape[1]) + 1e-9))
    quantiles = np.arange(1, per_axis) / per_axis
    edges = tuple(np.quantile(column, quantiles) for column in theta.T)
    pairs = zip(edges, theta.T, strict=True)
    index = tuple(np.searchsorted(e, c, side="right") for e, c in pairs)
    cell = np.ravel_multi_index(index, (per_axis,) * theta.shape[1])
    cells = per_axis ** theta.shape[1]
    count = np.bincount(cell, minlength=cells)
    hits = np.bincount(cell, weights=indicators, minlength=cells)
    lower, upper = _clopper_pearson(hits, count)
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = hits / count
    return CoverageBins(edges, count.astype(np.int64), estimate, lower, upper)
