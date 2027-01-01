import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_columns,
    as_levels,
    as_parameters,
    as_rng,
    miscoverage,
    positive_int,
    user_stacklevel,
    warn_reuse,
)
from fabulous._sampled import SampledSets
from fabulous.calibration._extrapolation import Extrapolation
from fabulous.calibration._inputs import check_labels
from fabulous.calibration.backends import _BOOSTING
from fabulous.diagnostics._local import _cell_counts
from fabulous.diagnostics._regions import (
    _BAND,
    Sets,
    _as_level,
    _clopper_pearson,
    _indicators,
    _inside,
    _parameter_names,
    _single,
    _volumes,
)
from fabulous.diagnostics._reports import (
    CoverageBins,
    CoverageReport,
    ExpectedCoverageReport,
    PowerReport,
    _in_range,
)
from fabulous.grid import Grid, _as_grid
from fabulous.results import ConfidenceSets
from fabulous.warnings import DiagnosticWarning

# The least refits whose smallest and largest values reach the tails of the band: the
# smallest of B draws has expected probability 1 / (B + 1), at most 2.5% from B = 39
_LEAST_REFITS = int(np.ceil(2 / miscoverage(_BAND))) - 1
# With fewer pairs the held-out tenth of early stopping leaves too few to split into two
# leaves of 50, so a leaf holds a third of the pairs instead (DECISIONS #207)
_FULL_LEAF = 112
# With fewer pairs still, the estimate is the average over all of them
_FEWEST = 30


def coverage(
    sets_or_indicators: ConfidenceSets | SampledSets | Any,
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
    For a fitted calibrator, `Calibrator.coverage` computes the indicators and this estimate.

    With ``axes``, the fit and the cells use those columns of θ alone, and estimate
    C(θ_A) = P(Z = 1 ∣ θ_A), the coverage averaged over the other columns under the
    held-out pairs' distribution of θ: a view of p > 2 parameters in one or two
    dimensions, in which a local deficit along the averaged columns can be diluted. With
    indicators the fit equals that on ``theta[:, axes]``; with sets, membership is still
    decided at the full θᵢ; either way the report keeps ``axes`` to name its columns.

    Parameters
    ----------
    sets_or_indicators : ConfidenceSets, SampledSets or array_like of bool, shape (n,)
        Sets of the n held-out observations, or their indicators.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
        Where to report C(θ); by default at ``theta``, or its ``axes`` columns. It is not the
        grid of the sets, and corresponds to the ``report_grid`` of `diagnose`.
    level : float, optional
        The nominal level: required for indicators, and for sets of several levels, among
        their levels.
    n_boot : int, optional
        The number of bootstrap refits of the classifier, at least 39 for a 95% band; 0
        for a report without a band.
    bins : int, optional
        The most cells of the binned estimate: ⌊bins^(1/d)⌋ per axis, cut at quantiles,
        with d the number of columns fitted.
    axes : int, str or sequence of them, optional
        Distinct columns of θ to estimate coverage over, by index or, for sets whose grid has
        names, by name; all of them by default.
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

    DiagnosticWarning
        For fewer than 30 pairs, too few to estimate coverage as a function of θ: the
        estimate is then the fraction covered over all pairs, at every θ, with its exact
        95% Clopper–Pearson interval as the band. For 1 ≤ ``n_boot`` < 39, too few refits
        for a 95% band. For points of ``grid`` in a gap of the held-out θ or outside
        them, with their count.

    GridWarning
        For a pair such as ``(-3, 3)`` as ``grid``, which is read as two values of θ.

    Notes
    -----
    Costs ``n_boot + 1`` classifier fits on n points. A leaf of the classifier's trees holds
    at least 50 pairs, or a third of them for fewer than 112 pairs. Where all the pairs are
    covered, or none, the refits are equal, so the band is the 95% Clopper–Pearson interval of
    the fraction over all pairs, as for fewer than 30 pairs. That interval holds for the average
    of C(θ) and can miss C(θ) at one θ; the binned intervals show each cell. Where some pairs
    are missed, but none near a θ, the refits hardly vary there either, and the band at that θ
    can still be close to [1, 1]. Read the binned interval of its cell instead. The report takes
    the names of its parameters from ``grid`` when it is a `Grid` with names, or else from the
    sets.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(2000, 1))
    >>> covered = rng.uniform(size=2000) < 0.9
    >>> report = fab.coverage(covered, theta, grid=[[0.0]], level=0.9, n_boot=39, rng=1)
    >>> bool(abs(report.estimate[0] - 0.9) < 0.05)
    True
    """
    generator = as_rng("rng", rng)
    theta_array = as_parameters("theta", theta)
    level = _as_level(level)
    bins = positive_int("bins", bins)
    known = _parameter_names(sets_or_indicators)
    n_boot, columns, where = _report_options(theta_array, n_boot, axes, grid, known)
    fitted = theta_array[:, columns]
    indicators, level = _inside(sets_or_indicators, theta_array, level, generator)
    if isinstance(sets_or_indicators, Sets):
        _warn_reuse(sets_or_indicators, theta_array)
    names = _names(where, known, columns)
    points = _points(where, fitted)
    few = len(fitted) < _FEWEST
    refits = 0 if few else n_boot
    estimate, lower, upper = _bands(fitted, indicators, points, refits, generator, _probability)
    if n_boot and (few or indicators.all() or not indicators.any()):
        # an average, whose refits do not vary where the indicators have one value
        ends = _clopper_pearson(indicators.sum(), len(fitted))
        lower, upper = (np.full(len(points), end) for end in ends)
    binned = _binned(fitted, indicators, bins)
    report = CoverageReport(
        points, estimate, lower, upper, level, binned, axes=_axes(columns, theta_array), names=names
    )
    report._counts = _cell_counts(fitted, indicators, level)
    return report


def expected_coverage(
    sets_or_indicators: ConfidenceSets | SampledSets | Any,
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
    sets_or_indicators : ConfidenceSets, SampledSets or array_like of bool, shape (n, L) or (n,)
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
    if isinstance(sets_or_indicators, Sets):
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
    sets_or_volumes: ConfidenceSets | SampledSets | Any,
    theta: Any,
    *,
    grid: Any = None,
    level: float | None = None,
    n_boot: int = 100,
    axes: Any = None,
    rng: np.random.Generator | int | None = None,
) -> PowerReport:
    """Estimate the expected volume V(θ) of any region method's sets from held-out pairs.

    The volumes |R(xᵢ)| are those of fabulous sets or given by any method. V(θ) = E[|R(X)| ∣ θ]
    is estimated by a gradient-boosted regression of the volumes on the true θᵢ, with bands
    from a nonparametric bootstrap of that fit, which show how much the fit moves with the data
    and are not confidence bands for V(θ).
    With ``axes``, the regression is on those columns of θ alone, as in `coverage`.
    For a fitted calibrator, `Calibrator.power` computes the sets and this estimate.

    Parameters
    ----------
    sets_or_volumes : ConfidenceSets, SampledSets or array_like of float, shape (n,)
        Sets of the n held-out observations, or their volumes. Every one of `SampledSets` must
        have been found.
    theta : array_like, shape (n, p)
        The true parameters of the held-out pairs.
    grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
        Where to report V(θ); by default at ``theta``, or its ``axes`` columns. It is not the
        grid of the sets, and corresponds to the ``report_grid`` of `diagnose`.
    level : float, optional
        The nominal level: required for volumes, and for sets of several levels, among
        their levels.
    n_boot : int, optional
        The number of bootstrap refits of the regression, at least 39 for a 95% band; 0
        for a report without a band.
    axes : int, str or sequence of them, optional
        Distinct columns of θ to estimate the volume over, as in `coverage`; all of them by
        default.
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

    DiagnosticWarning
        For fewer than 30 pairs, whose average volume is then the estimate at every θ, and
        for few refits and points outside the held-out θ, as in `coverage`.

    GridWarning
        For a pair as ``grid``, as in `coverage`.

    Notes
    -----
    Costs ``n_boot + 1`` regression fits on n points, with the leaves of `coverage`. The
    report takes the names of its parameters as that of `coverage` does.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(2000, 1))
    >>> volumes = 2 + theta[:, 0] ** 2 + rng.normal(scale=0.1, size=2000)
    >>> report = fab.power(volumes, theta, grid=[[0.0]], level=0.9, n_boot=39, rng=1)
    >>> bool(abs(report.estimate[0] - 2.0) < 0.1)
    True
    """
    generator = as_rng("rng", rng)
    theta_array = as_parameters("theta", theta)
    level = _as_level(level)
    known = _parameter_names(sets_or_volumes)
    n_boot, columns, where = _report_options(theta_array, n_boot, axes, grid, known)
    fitted = theta_array[:, columns]
    if isinstance(sets_or_volumes, Sets):
        sets = _single(sets_or_volumes, theta_array, level)
        volumes, level = _volumes(sets), float(sets.levels[0])
        _warn_reuse(sets_or_volumes, theta_array)
    else:
        if level is None:
            raise ValueError("level is required with volumes: the regions' nominal level")
        volumes = _in_range("volumes", sets_or_volumes, len(theta_array))
    names = _names(where, known, columns)
    points = _points(where, fitted)
    estimate, lower, upper = _bands(fitted, volumes, points, n_boot, generator, _mean)
    return PowerReport(
        points, estimate, lower, upper, level, axes=_axes(columns, theta_array), names=names
    )


def _report_options(
    theta: FloatArray,
    n_boot: Any,
    axes: Any,
    grid: Any,
    known: tuple[str, ...] | None,
    name: str = "grid",
) -> tuple[int, tuple[int, ...], Grid | None]:
    # the refits, the columns of θ to fit on, which `axes` gives by index or by the `known`
    # names, and where to report, None for θ itself. The calibrator's methods check them before
    # they evaluate the statistic; `name` is the argument that gave the grid
    p = theta.shape[1]
    columns = tuple(range(p)) if axes is None else as_columns("axes", axes, p, known)
    where = _where(grid, len(columns), name)
    if where is not None and known is not None:
        fitted = tuple(known[j] for j in columns)
        check_labels(name, where.names, fitted, known, "the fitted columns of theta have")
    return _refits(n_boot), columns, where


def _axes(columns: tuple[int, ...], theta: FloatArray) -> tuple[int, ...] | None:
    # a report's axes: none given for all the columns of θ in order
    return None if columns == tuple(range(theta.shape[1])) else columns


def _refits(n_boot: Any) -> int:
    if isinstance(n_boot, bool) or not isinstance(n_boot, int | np.integer):
        raise TypeError(f"n_boot must be a nonnegative integer, got {n_boot!r}")
    if n_boot < 0:
        raise ValueError(f"n_boot must be a nonnegative integer, got {n_boot}")
    return int(n_boot)


def _where(grid: Any, d: int, name: str) -> Grid | None:
    # where to report: the points of the grid, one column for each of the d fitted
    if grid is None:
        return None
    where = _as_grid(name, grid)
    if where.dim != d:
        raise ValueError(
            f"{name} must have shape (n, {d}), one column per column of theta "
            f"fitted (all, or those of axes), got shape {where.points.shape}"
        )
    return where


def _names(
    where: Grid | None, known: tuple[str, ...] | None, columns: tuple[int, ...]
) -> tuple[str, ...] | None:
    # the names of the fitted columns of θ: those of the report's grid, or else the known ones
    if where is not None and where.names is not None:
        return where.names
    return None if known is None else tuple(known[j] for j in columns)


def _points(where: Grid | None, fitted: FloatArray) -> FloatArray:
    # the θ of the report, after the warning for those that the held-out θ do not reach
    if where is None:
        return fitted
    _warn_extrapolation(where.points, fitted)
    return where.points


def _warn_extrapolation(points: FloatArray, theta: FloatArray) -> None:
    if (theta == theta[0]).all():  # one value has no spacing to compare a distance with
        beyond = (points != theta[0]).any(axis=1)
    else:
        # no nuisances: one point of dimension 0
        beyond = Extrapolation.from_parameters(theta).beyond(points, np.empty((1, 0)))
    if beyond.any():
        _warn(
            f"{beyond.sum()} of {len(points)} points of the report lie in a gap of the held-out "
            "parameters or outside them, so the estimate extrapolates there; report where "
            "held-out pairs were simulated, or simulate pairs that cover those points"
        )


def _warn(message: str) -> None:
    warnings.warn(message, DiagnosticWarning, stacklevel=user_stacklevel())


def _warn_reuse(sets: Sets, theta: FloatArray) -> None:
    if sets._membership is not None:
        warn_reuse(sets._membership.shared(theta), len(theta))


def _bands(
    theta: FloatArray,
    values: Any,
    points: FloatArray,
    n_boot: int,
    rng: np.random.Generator,
    smooth: Callable[..., tuple[FloatArray, int | None]],
) -> tuple[FloatArray, FloatArray | None, FloatArray | None]:
    # the smoothed estimate at the points and its central bootstrap band, if any; each
    # refit runs the estimate's boosting iterations, since a resample's held-out rows would
    # repeat its training rows and early stopping would regularize the refits unlike the
    # estimate
    if len(theta) < _FEWEST:
        _warn(
            f"{len(theta)} pairs are too few to estimate a function of the parameters, so the "
            f"estimate is the average over all of them at every point; use at least {_FEWEST}, "
            "and many more to resolve where the coverage or the volume changes"
        )
        smooth = _average
    estimate, iterations = smooth(theta, values, points, rng, None)
    if not n_boot:
        return estimate, None, None
    if n_boot < _LEAST_REFITS:
        _warn(
            f"n_boot={n_boot} refits are too few for a {_BAND:.0%} band, which comes out too "
            f"narrow; use at least {_LEAST_REFITS}, or n_boot=0 for a report without a band"
        )
    draws = rng.integers(len(theta), size=(n_boot, len(theta)))
    boot = np.array([smooth(theta[i], values[i], points, rng, iterations)[0] for i in draws])
    lower, upper = np.quantile(boot, [(1 - _BAND) / 2, (1 + _BAND) / 2], axis=0)
    return estimate, lower, upper


def _average(
    theta: FloatArray, values: Any, points: FloatArray, rng: np.random.Generator, iterations: Any
) -> tuple[FloatArray, None]:
    return np.full(len(points), np.mean(values)), None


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
    # a sum of trees can fall below the smallest value fitted, and no volume is negative
    return np.maximum(model.predict(points), 0.0), int(model.n_iter_)


def _options(
    n: int, rng: np.random.Generator, iterations: int | None, stoppable: bool = True
) -> dict[str, Any]:
    # the §7.6 setting, seeded: `iterations` fixed, or found by early stopping on a held-out
    # tenth when the caller's sample allows it
    options: dict[str, Any] = {**_BOOSTING, "random_state": int(rng.integers(2**32))}
    if n < _FULL_LEAF:
        options["min_samples_leaf"] = n // 3
    if iterations is not None:
        options.update(early_stopping=False, max_iter=iterations)
    elif not stoppable:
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
