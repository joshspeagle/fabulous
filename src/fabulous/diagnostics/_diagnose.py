import textwrap
from collections.abc import Iterator
from typing import Any

import numpy as np

from fabulous._arrays import FloatArray, check_paired, counted, miscoverage
from fabulous._warnings import each_once
from fabulous.calibration import Calibrator
from fabulous.calibration._calibrator import check_calibrator
from fabulous.diagnostics._estimate import _report_options, coverage, expected_coverage, power
from fabulous.diagnostics._local import _cell_counts, _Counts, _smallest_pvalue
from fabulous.diagnostics._regions import _BAND
from fabulous.diagnostics._reports import (
    CoverageReport,
    ExpectedCoverageReport,
    PowerReport,
    _p_equals,
)
from fabulous.plot._axes import _legend
from fabulous.plot._critical import _draw, _flagged_ranges


class Diagnosis:
    """The diagnostics of a calibrator's sets from one evaluation of its statistic.

    Made by `diagnose`.

    Attributes
    ----------
    coverage : dict of float to CoverageReport
        At each level, the estimate of the local coverage C(θ), over the ``axes`` given to
        `diagnose`. `pvalue` tests the coverage over all the parameters.
    expected_coverage : ExpectedCoverageReport
        The fraction of the pairs covered, at all the levels.
    power : dict of float to PowerReport, or None
        At each level, the expected volume of the sets; None without a grid.
    theta : ndarray, shape (n, p)
        The parameters θᵢ of the held-out pairs.
    statistics : ndarray, shape (n,)
        The statistics λ(xᵢ; θᵢ).
    critical_values : ndarray, shape (n, L)
        The critical values ĉ_α(θᵢ) at the L levels, which ``expected_coverage.levels`` holds.

    Examples
    --------
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> theta = model.prior.sample(3000, rng=0)
    >>> x = model.simulate(theta, rng=1)
    >>> calibrator = fab.Calibrator(model.posterior, levels=[0.68, 0.9], random_state=2)
    >>> calibrator = calibrator.fit(theta[:2000], x[:2000])
    >>> diagnosis = fab.diagnose(calibrator, theta[2000:], x[2000:], n_boot=0, rng=3)
    >>> list(diagnosis.coverage)
    [0.68, 0.9]
    >>> diagnosis.critical_values.shape
    (1000, 2)
    """

    coverage: dict[float, CoverageReport]
    expected_coverage: ExpectedCoverageReport
    power: dict[float, PowerReport] | None
    theta: FloatArray
    statistics: FloatArray
    critical_values: FloatArray
    # what pvalue tests at each level: the counts in cells of all the parameters
    _counts: dict[float, _Counts]
    # the mean volume of the sets of the pairs at each level, None without a grid
    _volumes: dict[float, float] | None
    # the ranges of one parameter that the fit's check of its own pairs flagged
    _flagged: list[tuple[float, float]]

    def __init__(self) -> None:
        raise TypeError("a Diagnosis is made by fabulous.diagnose")

    @classmethod
    def _trusted(
        cls,
        coverage: dict[float, CoverageReport],
        expected_coverage: ExpectedCoverageReport,
        power: dict[float, PowerReport] | None,
        theta: FloatArray,
        statistics: FloatArray,
        critical_values: FloatArray,
        counts: dict[float, _Counts],
        volumes: dict[float, float] | None,
        flagged: list[tuple[float, float]],
    ) -> "Diagnosis":
        made = cls.__new__(cls)
        made.coverage, made.expected_coverage, made.power = coverage, expected_coverage, power
        made.theta, made.statistics, made.critical_values = theta, statistics, critical_values
        made._counts, made._volumes, made._flagged = counts, volumes, flagged
        return made

    def pvalue(self) -> float:
        """The p-value of a test that coverage is at least nominal at every θ and level.

        It is the smallest `CoverageReport.pvalue` over the levels, times their number, of the
        coverage over all the parameters whatever ``axes`` the reports are over.

        Returns
        -------
        float

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(3000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
        >>> calibrator = calibrator.fit(theta[:2000], x[:2000])
        >>> diagnosis = fab.diagnose(calibrator, theta[2000:], x[2000:], n_boot=0, rng=3)
        >>> diagnosis.pvalue() == diagnosis.coverage[0.9].pvalue()
        True
        """
        return min(1.0, min(self._pvalues().values()))

    def _pvalues(self) -> dict[float, float]:
        # corrected for the number of levels
        k = len(self._counts)
        return {level: k * _smallest_pvalue(each, level) for level, each in self._counts.items()}

    def summary(self) -> str:
        """A few lines: whether coverage is below nominal, what the test sees, and each level.

        The first line names each level at which the average coverage is below nominal, since
        the band of `ExpectedCoverageReport.band` lies below it, and those at which the test of
        `pvalue` finds coverage below nominal, at the 5% level over all of them. The line of
        a level gives the number of cells that its test counts pairs in, the average coverage
        with that band, the lowest estimate of the report and, with a grid, the mean volume of the
        sets of all the pairs.

        Returns
        -------
        str

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(3000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
        >>> calibrator = calibrator.fit(theta[:2000], x[:2000])
        >>> diagnosis = fab.diagnose(calibrator, theta[2000:], x[2000:], n_boot=0, rng=3)
        >>> print(diagnosis.summary())  # doctest: +ELLIPSIS
        The test does not find coverage below nominal (p = ...).
        The test counts the covered pairs of 1000 in cells of θ, the smallest of ... pairs...
        Level 0.9: tests 31 cells; average coverage 0... (95% band 0... to 0...), lowest ...
        """
        n, sizes = len(self.theta), [size for size, _ in self._counts.values()]
        pairs = "pairs form" if n > 1 else "pair forms"
        sees = f"The test is of average coverage, since the {n} {pairs} one cell."
        if max(map(len, sizes)) > 1:
            least = int(min(map(np.min, sizes)))
            sees = (
                f"The test counts the covered pairs of {n} in cells of θ, the smallest of "
                f"{counted(least, 'pair')}. It can miss a shallow shortfall, and one in a "
                "part of θ much smaller than a cell."
            )
        return "\n".join([self._finding(), sees, *self._levels()])

    def _finding(self) -> str:
        # what the band of average coverage and the test find, in one line
        p = _p_equals(self.pvalue())
        low = [f"{level:g}" for level, each in self._pvalues().items() if each < miscoverage(_BAND)]
        average = [
            f"{level:g} ({average:.3f}, 95% band {lower:.3f} to {upper:.3f})"
            for level, average, lower, upper in self._averages()
            if upper < level
        ]
        found = f"The test finds coverage below nominal {_at_levels(low)} ({p})."
        if average:
            below = f"Average coverage is below nominal {_at_levels(average)}"
            return f"{below}. {found}" if low else f"{below}; {p} for the test in cells of θ."
        return found if low else f"The test does not find coverage below nominal ({p})."

    def _averages(self) -> Iterator[tuple[float, float, float, float]]:
        # each level with its average coverage and the band
        expected = self.expected_coverage
        return zip(self.coverage, expected.estimate, *expected.band(), strict=True)

    def _levels(self) -> Iterator[str]:
        # a line for each level
        for level, average, lower, upper in self._averages():
            report, cells = self.coverage[level], len(self._counts[level][0])
            theta, least = report.worst()
            tests = f"{cells} cells" if cells > 1 else "average coverage only (one cell)"
            line = (
                f"Level {level:g}: tests {tests}; average coverage {average:.3f} (95% band "
                f"{lower:.3f} to {upper:.3f}), lowest estimate {least:.3f} at "
                f"{report._at(theta)}{self._over(report)}"
            )
            if self._volumes is not None:
                line += f", mean volume of the sets {self._volumes[level]:.4g}"
            yield line

    def _over(self, report: CoverageReport | PowerReport) -> str:
        # what tells a report over fewer parameters from one over all of them
        fewer = len(report.axes) < self.theta.shape[1]
        return ", averaged over the other parameters" if fewer else ""

    def plot(self) -> Any:
        """Draw the diagnostics as the panels of one figure, under the first line of `summary`.

        For each level the local coverage and, with a grid, the expected volume beside it; then
        the expected coverage at all levels and, for a calibrator of one parameter, the critical
        values over the statistics of the held-out pairs, as `fabulous.plot.critical_values`.
        The first two are drawn over one or two parameters. A `Diagnosis` over more has no such
        panels: give `diagnose` one or two ``axes`` to see the coverage over them.

        Returns
        -------
        ndarray of matplotlib.axes.Axes, shape (k,)
            The k panels in that order.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(3000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
        >>> calibrator = calibrator.fit(theta[:2000], x[:2000])
        >>> diagnosis = fab.diagnose(calibrator, theta[2000:], x[2000:], n_boot=0, rng=3)
        >>> diagnosis.plot().shape  # coverage, expected coverage, critical values
        (3,)
        """
        import matplotlib.pyplot as plt
        from matplotlib.layout_engine import ConstrainedLayoutEngine

        reports: list[CoverageReport | PowerReport] = []
        for level, report in self.coverage.items():
            if len(report.axes) <= 2:
                reports += [report] if self.power is None else [report, self.power[level]]
        one = self.theta.shape[1] == 1
        panels = len(reports) + 1 + one
        # two, so that the coverage and the volume of a level share a row
        columns = min(panels, 2)
        rows = -(-panels // columns)
        # room between a color bar's label and the next panel's
        layout, size = ConstrainedLayoutEngine(wspace=0.06), (5 * columns, 4.5 * rows)
        figure, grid = plt.subplots(rows, columns, figsize=size, squeeze=False, layout=layout)
        figure.suptitle(textwrap.fill(self._finding(), 45 * columns))
        axes = grid.ravel()
        for ax in axes[panels:]:
            ax.set_axis_off()
        for ax, each in zip(axes, reports, strict=False):
            each.plot(ax=ax).set_title(f"level {each.level:g}{self._over(each)}")
        self.expected_coverage.plot(ax=axes[len(reports)])
        if one:
            ax, order = axes[panels - 1], np.argsort(self.theta[:, 0])
            line, curves = self.theta[order, 0], self.critical_values[order]
            levels = self.expected_coverage.levels
            _draw(ax, self.theta[:, 0], self.statistics, line, curves, levels, self._flagged)
            ax.set_xlabel(axes[0].get_xlabel())
        for ax in axes[:panels]:
            if ax.get_legend() is not None:
                # below the panel, whose data can fill it, and each line of its label
                below = -0.16 - 0.06 * ax.get_xlabel().count("\n")
                _legend(ax, loc="upper center", bbox_to_anchor=(0.5, below), ncols=2)
        return axes[:panels]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._finding()})"


def _at_levels(names: list[str]) -> str:
    return f"at level{'s' if len(names) > 1 else ''} {', '.join(names)}"


def diagnose(
    calibrator: Calibrator,
    theta: Any,
    x: Any,
    level: Any = None,
    *,
    grid: Any = None,
    report_grid: Any = None,
    n_boot: int = 100,
    axes: Any = None,
    randomize: bool = False,
    rng: np.random.Generator | int | None = None,
    batch_size: int | None = None,
) -> Diagnosis:
    """Diagnose a calibrator's sets on held-out pairs (θᵢ, xᵢ): coverage, volume and cutoffs.

    It gives the results of `Calibrator.coverage`, `expected_coverage`,
    `Calibrator.critical_values` and, with a ``grid``, `Calibrator.power`, at each level, with
    the statistic evaluated at the pairs once and on the grid once. The pairs must be
    simulated apart from the calibration pairs and from those that trained the model.

    Parameters
    ----------
    calibrator : Calibrator
        A fitted calibrator with its statistic. For another region method, give its indicators
        to `coverage` and `expected_coverage`.
    theta : array_like, shape (n, p)
        The parameters of interest the observations were simulated at.
    x : array_like or tensor, shape (n, *event_shape)
    level : float or sequence of float, optional
        The levels, as in `Calibrator.contains`; by default all those of the fit.
    grid : Grid or array_like, shape (m, p), optional
        The grid of the sets whose volumes are estimated, as in `Calibrator.confidence_sets`,
        which should hold the sets of all n observations. Without it there is no estimate of the
        volume. It does not choose where the reports are, as the ``grid`` of `coverage` does.
    report_grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
        Where to report the local coverage and the volume, the ``grid`` of `coverage` and
        `power`; by default at ``theta``, or its ``axes`` columns.
    n_boot : int, optional
        The refits of each band, as in `coverage`.
    axes : int, str or sequence of them, optional
        The columns of θ that the reports of the local coverage and the volume, and their
        panels, are over, by index or by the calibration's names; all of them by default. The
        test and its p-value use all the columns for any ``axes``.
    randomize : bool, default False
        Whether to use smoothed conformal p-values, as in `Calibrator.pvalues`.
    rng : numpy.random.Generator, int or None, optional
        The source of randomness. An integer gives each result the seed of a separate call.
    batch_size : int, optional
        Passed to `Statistic.paired` and `Statistic.grid`.

    Returns
    -------
    Diagnosis
        Its reports have the names of ``report_grid``, or without them those of ``grid``, or else
        those of the calibration's θ.

    Raises
    ------
    TypeError
        For anything other than a `Calibrator`, such as a search of scikit-learn in place of its
        ``best_estimator_``, or one without a statistic.
    ValueError
        For a level that `Calibrator.contains` refuses, or without ``level`` for a calibrator
        fitted without levels.

    Warns
    -----
    DataReuseWarning
        When rows of ``theta`` are among the calibration parameters, with their count.
    DiagnosticWarning, GridWarning
        As `Calibrator.coverage` and `Calibrator.power`, once each.

    Notes
    -----
    Costs n evaluations of the statistic and, at each level, ``n_boot + 1`` classifier fits.
    A grid of m points adds n · m evaluations and ``n_boot + 1`` regression fits at each level.
    With a discrete statistic the critical values need more of them, as in `Calibrator.contains`.
    The test sorts the pairs a few times for each parameter, at each level.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> theta = np.random.default_rng(0).uniform(-6, 6, (4000, 1))
    >>> x = model.simulate(theta, rng=1)
    >>> calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
    >>> calibrator = calibrator.fit(theta[:3000], x[:3000])
    >>> inside = np.abs(theta[3000:, 0]) < 2  # whose sets the grid holds whole
    >>> diagnosis = fab.diagnose(
    ...     calibrator,
    ...     theta[3000:][inside],
    ...     x[3000:][inside],
    ...     grid=fab.Grid.regular([-6, 6], 241),
    ...     n_boot=0,
    ...     rng=3,
    ... )
    >>> diagnosis.pvalue() > 0.05
    True
    >>> bool(abs(diagnosis.power[0.9].estimate.mean() - 3.3) < 0.5)
    True
    """
    check_calibrator(
        calibrator,
        "; for another region method, give its indicators to coverage and expected_coverage",
    )
    level = calibrator.levels_ if level is None else level
    statistic, levels = calibrator._check_membership(level, "diagnose")
    levels = np.unique(levels)
    fitted = calibrator._fitted
    # before the statistic, which may take long, is evaluated
    points = fitted.inputs.parameters(theta)
    check_paired(points, fitted.inputs.observations(x))
    names = fitted.inputs.labels
    _, axes, where = _report_options(points, n_boot, axes, report_grid, names, "report_grid")
    if grid is not None:
        grid = fitted.inputs.grid(grid)
        names = grid.names
    options: dict[str, Any] = {"grid": where, "n_boot": n_boot, "axes": axes, "rng": rng}
    with each_once():
        points, t, inside = calibrator._contains(
            statistic, theta, x, levels, randomize, rng, batch_size
        )
        local = {
            float(level): coverage(covered, points, level=level, **options)
            for level, covered in zip(levels, inside.T, strict=True)
        }
        expected = expected_coverage(inside, points, levels=levels)
        volumes = means = None
        if grid is not None:
            sets = calibrator.confidence_sets(
                grid, x, levels, randomize=randomize, rng=rng, batch_size=batch_size
            )
            each = {level: sets._one_level(level).volume[:, 0] for level in local}
            means = {level: float(volume.mean()) for level, volume in each.items()}
            volumes = {
                level: power(volume, points, level=level, **options)
                for level, volume in each.items()
            }
        cutoffs = calibrator.critical_values(points, levels)
    reports: list[CoverageReport | PowerReport] = [*local.values(), *(volumes or {}).values()]
    for report in reports:
        report._name(names)
    # of all the parameters, as the reports over all of them have them
    counts = {
        level: (report._whole and report._counts) or _cell_counts(points, covered, level)
        for (level, report), covered in zip(local.items(), inside.T, strict=True)
    }
    flagged = _flagged_ranges(calibrator) if points.shape[1] == 1 else []
    return Diagnosis._trusted(local, expected, volumes, points, t, cutoffs, counts, means, flagged)
