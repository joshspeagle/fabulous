import abc
import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from fabulous import plot as plotting
from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_float64,
    as_levels,
    as_parameters,
    miscoverage,
    positive_int,
    symbols,
)
from fabulous._files import Saved, pack_names, unpack_names
from fabulous._tables import data_frame, html_table
from fabulous.diagnostics._local import _Counts, _smallest_pvalue
from fabulous.diagnostics._regions import _BAND, _clopper_pearson
from fabulous.grid import _check_names


class CoverageBins(NamedTuple):
    """The binned estimate of coverage: a partition of θ at quantiles of each axis.

    Attributes
    ----------
    edges : tuple of ndarray
        The inner cell edges along each axis, quantiles of the diagnostic θ; in one
        dimension the cells hold equal counts.
    size : ndarray of int, shape (c,)
        The number of indicators in each cell, in C order over the axes' cells.
    estimate, lower, upper : ndarray, shape (c,)
        The fraction covered and its two-sided 95% Clopper–Pearson interval, an exact
        statement about the average of C(θ) over the cell; NaN for an empty cell.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> rng = np.random.default_rng(0)
    >>> theta = rng.uniform(-1, 1, size=(1000, 1))
    >>> covered = rng.uniform(size=1000) < 0.9
    >>> bins = fab.coverage(covered, theta, level=0.9, bins=4, n_boot=0, rng=1).bins
    >>> bins.size.tolist()
    [250, 250, 250, 250]
    """

    edges: tuple[FloatArray, ...]
    size: npt.NDArray[np.int64]
    estimate: FloatArray
    lower: FloatArray
    upper: FloatArray


# the entries of a saved file for the fields of CoverageBins after its edges
_CELLS = tuple(f"bins_{field}" for field in CoverageBins._fields[1:])
# and for the counts that CoverageReport.pvalue tests
_COUNTS = ("cells_size", "cells_covered")


class _Report(Saved):
    # a quantity estimated at each θ, with its band if any, for regions of a nominal level
    _largest: float  # the quantity's largest possible value; its smallest is 0
    # whether lower and upper are an interval at each θ from simulations there, as those of
    # the exact diagnostics, which a plot does not join into a band
    _intervals = False
    # reports pickled by 0.6.0 have no names, and do not say whether θ has all columns of the
    # parameter
    names: tuple[str, ...] | None = None
    _whole = False

    def __init__(
        self,
        theta: Any,
        estimate: Any,
        lower: Any,
        upper: Any,
        level: float,
        *,
        axes: Any,
        names: Any,
    ):
        self.theta = as_parameters("theta", theta)
        k, d = self.theta.shape
        self.axes = _report_axes(axes, d)
        self._whole = axes is None
        self.names = _check_names(names, d)
        self.estimate = _in_range("estimate", estimate, k, self._largest)
        self.lower: FloatArray | None = None
        self.upper: FloatArray | None = None
        if lower is not None or upper is not None:
            self.lower = _in_range("lower", lower, k, self._largest)
            self.upper = _in_range("upper", upper, k, self._largest)
            crossed = np.flatnonzero(self.lower > self.upper)
            if crossed.size:
                raise ValueError(
                    f"lower must be at most upper; rows {crossed[:5].tolist()} are not"
                )
        self.level = float(as_levels("level", level))

    @abc.abstractmethod
    def summary(self) -> str: ...

    def _labels(self) -> tuple[str, ...]:
        # what plots and summaries call θ's columns: their names, or θ for a parameter of one
        # column and θ1 for the first of several
        if self.names is None and self._whole:
            return symbols("θ", len(self.axes))
        return self.names or tuple(f"θ{j + 1}" for j in self.axes)

    def _name(self, names: tuple[str, ...] | None) -> None:
        # by the names of all the parameters, where no grid named the report's columns
        if self.names is None and names is not None:
            self.names = tuple(names[j] for j in self.axes)

    def _at(self, theta: FloatArray) -> str:
        # "θ = [..]" over all the parameter's columns when they have no names,
        # "(θ2, θ4) = [..]" or "(mass, age) = [..]" otherwise
        whole = self.names is None and self._whole
        where = "θ" if whole else ", ".join(self._labels())
        if len(self.axes) > 1 and not whole:
            where = f"({where})"
        return f"{where} = {np.array2string(theta, precision=3)}"

    def to_frame(self) -> Any:
        """The report as a table with one row for each θ.

        The columns are one for each column of ``theta``, with its name or θ (θ1, θ2, … for
        several), then ``level`` (the nominal one, in every row), ``estimate``, ``lower``
        and ``upper``, which are NaN in a report without a band. The ``bins`` of a
        `CoverageReport` are not in the table.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ImportError
            Without pandas, which fabulous does not install.

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.CoverageReport(
        ...     [[0.0], [1.0]], [0.9, 0.7], [0.85, 0.6], [0.95, 0.8], 0.9, names=["mass"]
        ... )
        >>> report.to_frame()
           mass  level  estimate  lower  upper
        0   0.0    0.9       0.9   0.85   0.95
        1   1.0    0.9       0.7   0.60   0.80
        """
        return data_frame(
            [
                *zip(self._labels(), self.theta.T, strict=True),
                ("level", self.level),
                ("estimate", self.estimate),
                ("lower", np.nan if self.lower is None else self.lower),
                ("upper", np.nan if self.upper is None else self.upper),
            ]
        )

    def _pack(self) -> dict[str, Any]:
        packed = {
            "theta": self.theta,
            "estimate": self.estimate,
            "level": self.level,
            "intervals": self._intervals,
            **pack_names(self.names),
        }
        if self.lower is not None and self.upper is not None:
            packed |= {"lower": self.lower, "upper": self.upper}
        if not self._whole:
            packed["axes"] = self.axes
        return packed

    @classmethod
    def _unpack(cls, arrays: dict[str, Any]) -> Any:
        report = cls(
            arrays["theta"],
            arrays["estimate"],
            arrays.get("lower"),
            arrays.get("upper"),
            float(arrays["level"]),
            axes=arrays.get("axes"),
            names=unpack_names(arrays),
        )
        report._intervals = bool(arrays["intervals"])
        return report

    def _repr_html_(self) -> str:
        columns = [*zip(self._labels(), self.theta.T, strict=True), ("estimate", self.estimate)]
        if self.lower is not None:
            columns += [("lower", self.lower), ("upper", self.upper)]
        return html_table(repr(self), columns, len(self.theta))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.summary()})"


class CoverageReport(_Report):
    """The estimated coverage C(θ) = P(θ ∈ R(X) ∣ θ) of a region method, with bands.

    Parameters
    ----------
    theta : array_like, shape (k, p)
        The parameter values at which coverage is reported.
    estimate : array_like, shape (k,)
        The estimate of C(θ), in [0, 1].
    lower, upper : array_like, shape (k,), or None
        Its band, in [0, 1]; both None for a report without one.
    level : float
        The nominal level of the regions.
    bins : CoverageBins, optional
        The binned estimate, for reports of `coverage`.
    axes : sequence of int, optional
        The parameter's columns that ``theta``'s are, for a report over chosen axes
        (`coverage`'s ``axes``); 0, …, p − 1 by default.
    names : sequence of str, optional
        One distinct name per column of ``theta``, for plots and summaries.

    Attributes
    ----------
    theta : ndarray, shape (k, p)
    estimate : ndarray, shape (k,)
    lower, upper : ndarray, shape (k,), or None
    level : float
    bins : CoverageBins or None
    axes : tuple of int
    names : tuple of str or None

    Examples
    --------
    >>> import fabulous as fab
    >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.85, 0.6], [0.95, 0.8], 0.9)
    >>> report.undercovered()
    array([[1.]])
    >>> print(report.summary())
    nominal 0.900, mean 0.800, minimum 0.700 at θ = [1.], under-covering 1 of 2 (50.0%)
    """

    _largest = 1.0
    # the counts that pvalue tests, in cells of θ or at each θ of an exact report; none in a
    # report built by hand or pickled by 0.7.0
    _counts: _Counts | None = None

    def __init__(
        self,
        theta: Any,
        estimate: Any,
        lower: Any,
        upper: Any,
        level: float,
        bins: CoverageBins | None = None,
        *,
        axes: Any = None,
        names: Sequence[str] | None = None,
    ):
        super().__init__(theta, estimate, lower, upper, level, axes=axes, names=names)
        self.bins = None if bins is None else _check_bins(bins, self.theta.shape[1])

    def undercovered(self, tol: float = 0.0) -> FloatArray:
        """The θ whose upper band is below the nominal level minus ``tol``, shape (u, p).

        Use `pvalue` as evidence that coverage is below nominal somewhere, and `undercovered`
        to find the θ to examine. It has no stated error rate, and it lists some θ in many
        reports of a valid method.

        Parameters
        ----------
        tol : float, optional
            A margin below the nominal level, nonnegative.

        Returns
        -------
        ndarray, shape (u, p)

        Raises
        ------
        ValueError
            For a report without a band.

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9)
        >>> report.undercovered(tol=0.05)
        array([[1.]])
        """
        if not tol >= 0:
            raise ValueError(f"tol must be nonnegative, got {tol!r}")
        if self.upper is None:
            raise ValueError(
                "this report has no band, which flags the θ that under-cover; estimate it "
                "with n_boot > 0"
            )
        return self.theta[self._below(tol)]

    def _below(self, tol: float) -> BoolArray:
        # the screening flag of undercovered, which plot marks too; none without a band
        if self.upper is None:
            return np.zeros(len(self.theta), dtype=bool)
        return self.upper < self.level - tol

    def pvalue(self) -> float:
        """The p-value of a test that coverage is at least nominal at every θ.

        A small value is evidence that C(θ) < 1 − α at some θ. A large one does not exclude
        that. The test rejects a valid method with probability at most its level, at any number
        of pairs, when the pairs are independent of each other and held out: simulated apart
        from those that trained or calibrated the method. The coverage is that of the method as
        it was calibrated, so a calibration that is valid on average over calibration sets can
        be rejected for its own errors. `undercovered` locates the θ to look at.

        For a report of `coverage`, the pairs are counted in cells of θ at several scales: all
        pairs together, then halves, quarters and so on at medians, of each parameter and, with
        several parameters, of all of them in turn. If C(θ) ≥ 1 − α everywhere, the number
        covered among the m pairs of a cell is at least as large as a binomial count of m
        trials and probability 1 − α, in distribution. So P(Bin(m, 1 − α) ≤ covered) is a valid
        p-value for each cell, and the smallest times the number of cells is one for all θ.
        The smallest cells hold enough pairs to find a method that misses three times as often
        as nominal throughout one of them with probability one half. With few pairs, or many of
        equal θ, one cell is left, which holds all of them, and average coverage alone is
        tested, as `summary` says. A shortfall in a part of θ much smaller than a cell can pass.

        For a report of `coverage_exact`, the simulations at each θ take the place of the
        cells, and the test is of the reported θ alone. With ``axes``, the cells are of those
        columns, and the coverage tested is averaged over the others.

        The counts are made with the report, by at most about log₂ n sorts of the n pairs for
        each parameter and as many for all of them together.

        Returns
        -------
        float

        Raises
        ------
        ValueError
            For a report without the counts: one built from its values, or saved by a version
            before 0.8.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> rng = np.random.default_rng(0)
        >>> theta = rng.uniform(-1, 1, size=(2000, 1))
        >>> dip = np.where(theta[:, 0] > 0.8, 0.7, 0.9)  # on a tenth of the range
        >>> covered = rng.uniform(size=2000) < dip
        >>> fab.coverage(covered, theta, level=0.9, n_boot=0, rng=1).pvalue() < 0.05
        True
        """
        if self._counts is None:
            raise ValueError(
                "this report does not hold the counts of covered pairs that the test needs, "
                "since it was built from its values or saved by a version before 0.8; make it "
                "again with coverage or coverage_exact"
            )
        return _smallest_pvalue(self._counts, self.level)

    def _test(self) -> str:
        # the test in summary, with the averages that it is of
        if self._counts is None:
            return ""
        cells = len(self._counts[0])
        if self._intervals:
            tested = "coverage ≥ nominal at each θ"
        elif cells > 1:
            tested = f"coverage ≥ nominal in {cells} cells"
        else:
            tested = "average coverage ≥ nominal"
        return f"; test of {tested}: {_p_equals(self.pvalue())}"

    def plot(self, *, ax: Any = None, label: str | None = None, color: Any = None) -> Any:
        """Draw the estimate, its uncertainty and the nominal level: `fabulous.plot.coverage`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Where to draw; a new axis by default.
        label, color : optional
            The name in the legend and the color, for several reports on one axis.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9)
        >>> ax = report.plot()
        """
        return plotting.coverage(self, ax=ax, label=label, color=color)

    def _pack(self) -> dict[str, Any]:
        packed = super()._pack()
        if self.bins is not None:
            edges, *cells = self.bins
            packed |= zip(_CELLS, cells, strict=True)
            packed |= {f"bins_edges_{j}": array for j, array in enumerate(edges)}
        if self._counts is not None:
            packed |= zip(_COUNTS, self._counts, strict=True)
        return packed

    @classmethod
    def _unpack(cls, arrays: dict[str, Any]) -> Any:
        report = super()._unpack(arrays)
        if "bins_size" in arrays:
            p = report.theta.shape[1]
            edges = tuple(arrays[f"bins_edges_{j}"] for j in range(p))
            report.bins = _check_bins(CoverageBins(edges, *(arrays[name] for name in _CELLS)), p)
        if _COUNTS[0] in arrays:
            size, covered = (arrays[name] for name in _COUNTS)
            if size.ndim != 1 or size.shape != covered.shape or not np.all(covered <= size):
                raise ValueError("its counts of covered pairs do not fit its counts of pairs")
            report._counts = size, covered
        return report

    def worst(self) -> tuple[FloatArray, float]:
        """The θ of lowest estimated coverage and its estimate.

        Returns
        -------
        theta : ndarray, shape (p,)
        estimate : float

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.8, 0.6], [1.0, 0.8], 0.9)
        >>> report.worst()
        (array([1.]), 0.7)
        """
        i = int(np.argmin(self.estimate))
        return self.theta[i].copy(), float(self.estimate[i])

    def summary(self) -> str:
        """A one-line summary: nominal level, mean and minimum estimate, under-covering θ.

        Without a band, "no band" stands in place of the count of under-covering θ. A report of
        `coverage` or `coverage_exact` adds the p-value of `pvalue` and what it tests.

        Returns
        -------
        str

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0]], [0.91], [0.9], [0.92], 0.9)
        >>> report.summary()
        'nominal 0.900, mean 0.910, minimum 0.910 at θ = [0.], under-covering 0 of 1 (0.0%)'
        """
        theta, minimum = self.worst()
        flagged = "no band"
        if self.upper is not None:
            under = len(self.undercovered())
            flagged = f"under-covering {under} of {len(self.theta)} ({under / len(self.theta):.1%})"
        return (
            f"nominal {self.level:.3f}, mean {self.estimate.mean():.3f}, minimum "
            f"{minimum:.3f} at {self._at(theta)}, {flagged}{self._test()}"
        )


class PowerReport(_Report):
    """The expected volume V(θ) = E[|R(X)| ∣ θ] of a region method's sets, with bands.

    By Pratt's identity, V(θ) = ∫ P(θ′ ∈ R(X) ∣ θ) dθ′, the probability of covering each
    value θ′ integrated over them: of two methods that cover at the nominal level, the one
    of smaller expected volume covers false values less often on average over them, which
    is more power on average, not against every alternative.

    Parameters
    ----------
    theta : array_like, shape (k, p)
        The parameter values at which the volume is reported.
    estimate : array_like, shape (k,)
        The estimate of V(θ), nonnegative.
    lower, upper : array_like, shape (k,), or None
        Its band, nonnegative; both None for a report without one.
    level : float
        The nominal level of the regions.
    axes : sequence of int, optional
        The parameter's columns that ``theta``'s are, for a report over chosen axes
        (`coverage`'s ``axes``); 0, …, p − 1 by default.
    names : sequence of str, optional
        One distinct name per column of ``theta``, for plots and summaries.

    Attributes
    ----------
    theta : ndarray, shape (k, p)
    estimate : ndarray, shape (k,)
    lower, upper : ndarray, shape (k,), or None
    level : float
    axes : tuple of int
    names : tuple of str or None

    Examples
    --------
    >>> import fabulous as fab
    >>> report = fab.PowerReport([[0.0], [1.0]], [2.0, 3.0], [1.9, 2.8], [2.1, 3.2], 0.9)
    >>> print(report.summary())
    nominal 0.900, mean volume 2.5, largest 3 at θ = [1.]
    """

    _largest = np.inf

    def __init__(
        self,
        theta: Any,
        estimate: Any,
        lower: Any,
        upper: Any,
        level: float,
        *,
        axes: Any = None,
        names: Sequence[str] | None = None,
    ):
        super().__init__(theta, estimate, lower, upper, level, axes=axes, names=names)

    def plot(self, *, ax: Any = None, label: str | None = None, color: Any = None) -> Any:
        """Draw the expected volume and its uncertainty: `fabulous.plot.power`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Where to draw; a new axis by default.
        label, color : optional
            The name in the legend and the color, for several reports on one axis.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> report = fab.PowerReport([[0.0], [1.0]], [2.0, 3.0], [1.9, 2.8], [2.1, 3.2], 0.9)
        >>> ax = report.plot()
        """
        return plotting.power(self, ax=ax, label=label, color=color)

    def worst(self) -> tuple[FloatArray, float]:
        """The θ of largest expected volume and its estimate.

        Returns
        -------
        theta : ndarray, shape (p,)
        estimate : float

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.PowerReport([[0.0], [1.0]], [2.0, 3.0], [1.9, 2.8], [2.1, 3.2], 0.9)
        >>> report.worst()
        (array([1.]), 3.0)
        """
        i = int(np.argmax(self.estimate))
        return self.theta[i].copy(), float(self.estimate[i])

    def summary(self) -> str:
        """A one-line summary: nominal level, mean and largest expected volume.

        Returns
        -------
        str

        Examples
        --------
        >>> import fabulous as fab
        >>> fab.PowerReport([[0.0]], [2.0], [1.9], [2.1], 0.9).summary()
        'nominal 0.900, mean volume 2, largest 2 at θ = [0.]'
        """
        theta, largest = self.worst()
        return (
            f"nominal {self.level:.3f}, mean volume {self.estimate.mean():.4g}, largest "
            f"{largest:.4g} at {self._at(theta)}"
        )


class ExpectedCoverageReport(Saved):
    """The result of `expected_coverage`: the fraction covered at each nominal level.

    Parameters
    ----------
    levels : array_like, shape (L,)
        The nominal levels.
    estimate, lower, upper : array_like, shape (L,)
        The fraction covered at each level and its interval.
    n : int
        The number of held-out pairs.

    Attributes
    ----------
    levels, estimate, lower, upper : ndarray, shape (L,)
    n : int

    Examples
    --------
    >>> import fabulous as fab
    >>> report = fab.ExpectedCoverageReport(
    ...     [0.68, 0.9], [0.7, 0.85], [0.66, 0.82], [0.74, 0.88], 500
    ... )
    >>> print(report.summary())
    500 pairs; below nominal at 1 of 2 levels: 0.9 (0.850, 95% interval 0.820 to 0.880)
    """

    def __init__(self, levels: Any, estimate: Any, lower: Any, upper: Any, n: int):
        self.levels = np.atleast_1d(as_levels("levels", levels))
        k = len(self.levels)
        self.estimate, self.lower, self.upper = (
            _per_point(name, value, k, "level")
            for name, value in (("estimate", estimate), ("lower", lower), ("upper", upper))
        )
        self.n = positive_int("n", n)
        if (
            not (
                (0 <= self.lower) & (self.lower <= self.estimate) & (self.estimate <= self.upper)
            ).all()
            or not (self.upper <= 1).all()
        ):
            raise ValueError(
                "estimate, lower and upper must satisfy 0 <= lower <= estimate <= upper <= 1 "
                "at each level"
            )

    def undercovered(self) -> FloatArray:
        """The levels whose interval lies wholly below them, shape (u,).

        Each interval is exact at its own level; over several levels some fall below
        by chance more often than at one.

        Returns
        -------
        ndarray, shape (u,)

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.ExpectedCoverageReport(
        ...     [0.68, 0.9], [0.7, 0.85], [0.66, 0.82], [0.74, 0.88], 500
        ... )
        >>> report.undercovered()
        array([0.9])
        """
        return self.levels[self._below()]

    def _below(self) -> BoolArray:
        # the flag of undercovered, which summary and plot use too
        return self.upper < self.levels

    def band(self) -> tuple[FloatArray, FloatArray]:
        """A 95% band that holds the expected coverage at all the levels at once.

        ``lower`` and ``upper`` hold it at one level each. The band's Clopper–Pearson interval
        at each of the L levels has confidence 1 − 0.05/L, so by the union bound all of them
        hold with probability at least 0.95, whether or not the sets of different levels are
        nested.

        Returns
        -------
        lower, upper : ndarray, shape (L,)

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.ExpectedCoverageReport(
        ...     [0.68, 0.9], [0.7, 0.85], [0.66, 0.82], [0.74, 0.88], 500
        ... )
        >>> lower, upper = report.band()
        >>> upper.round(3)
        array([0.745, 0.884])
        """
        tail = miscoverage(_BAND) / len(self.levels) / 2
        return _clopper_pearson(np.rint(self.estimate * self.n), self.n, tail)

    def plot(
        self,
        *,
        difference: bool = False,
        ax: Any = None,
        label: str | None = None,
        color: Any = None,
    ) -> Any:
        """Draw the coverage against the nominal level: `fabulous.plot.expected_coverage`.

        Parameters
        ----------
        difference : bool, optional
            Whether to draw the coverage minus the nominal level, with a 95% band about zero
            for all the levels at once.
        ax : matplotlib.axes.Axes, optional
            Where to draw; a new axis by default.
        label, color : optional
            The name in the legend and the color, for several reports on one axis.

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
        >>> ax = report.plot()
        """
        return plotting.expected_coverage(
            self, difference=difference, ax=ax, label=label, color=color
        )

    def to_frame(self) -> Any:
        """The report as a table with one row for each nominal level.

        The columns are ``level``, ``estimate``, ``lower``, ``upper`` and ``n`` (the number
        of pairs, in every row).

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ImportError
            Without pandas, which fabulous does not install.

        Examples
        --------
        >>> import fabulous as fab
        >>> report = fab.ExpectedCoverageReport(
        ...     [0.68, 0.9], [0.7, 0.85], [0.66, 0.82], [0.74, 0.88], 500
        ... )
        >>> report.to_frame()
           level  estimate  lower  upper    n
        0   0.68      0.70   0.66   0.74  500
        1   0.90      0.85   0.82   0.88  500
        """
        return data_frame(list(self._pack().items()))

    def _pack(self) -> dict[str, Any]:
        return {
            "level": self.levels,
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "n": self.n,
        }

    @classmethod
    def _unpack(cls, arrays: dict[str, Any]) -> "ExpectedCoverageReport":
        levels, estimate = arrays["level"], arrays["estimate"]
        return cls(levels, estimate, arrays["lower"], arrays["upper"], arrays["n"].item())

    def _repr_html_(self) -> str:
        columns = self._pack()
        del columns["n"]  # in the caption
        return html_table(repr(self), list(columns.items()), len(self.levels))

    def summary(self) -> str:
        """A one-line summary: the number of pairs and the levels below their interval.

        Returns
        -------
        str

        Examples
        --------
        >>> import fabulous as fab
        >>> fab.ExpectedCoverageReport([0.9], [0.91], [0.88], [0.93], 500).summary()
        '500 pairs; below nominal at 0 of 1 levels'
        """
        below = self._below()
        found = "; ".join(
            f"{level:g} ({estimate:.3f}, 95% interval {lower:.3f} to {upper:.3f})"
            for level, estimate, lower, upper in zip(
                self.levels[below],
                self.estimate[below],
                self.lower[below],
                self.upper[below],
                strict=True,
            )
        )
        text = f"{self.n} pairs; below nominal at {int(below.sum())} of {len(self.levels)} levels"
        return f"{text}: {found}" if found else text

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.summary()})"


def _p_equals(p: float) -> str:
    return f"p = {p:.2g}" if p >= 1e-4 else "p < 0.0001"


def _report_axes(axes: Any, p: int) -> tuple[int, ...]:
    # a report's axes: one distinct nonnegative column of the parameter per column of θ
    if axes is None:
        return tuple(range(p))
    array = np.asarray(axes)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"axes must be a sequence of integers, got {axes!r}")
    if len(array) != p or len(np.unique(array)) != p or (array < 0).any():
        raise ValueError(
            f"axes must be {p} distinct nonnegative columns, one per column of theta, got {axes!r}"
        )
    return tuple(int(j) for j in array)


def _check_bins(bins: CoverageBins, p: int) -> CoverageBins:
    # the arrays of a partition of θ's p columns, whose shapes agree
    edges = tuple(as_float64("bins.edges", edge) for edge in bins.edges)
    if len(edges) != p or any(edge.ndim != 1 for edge in edges):
        raise ValueError(f"bins.edges must be {p} vectors, one per column of theta")
    if not np.issubdtype(np.asarray(bins.size).dtype, np.integer):
        raise TypeError("bins.size must be integers, the number of pairs in each cell")
    cells = math.prod(len(edge) + 1 for edge in edges)
    size, *others = (
        _per_point(f"bins.{field}", value, cells, "cell")
        for field, value in zip(CoverageBins._fields[1:], bins[1:], strict=True)
    )
    return CoverageBins(edges, size.astype(np.int64), *others)


def _in_range(name: str, value: Any, k: int, largest: float = np.inf) -> FloatArray:
    # one finite value in [0, largest] per θ; a value outside by rounding error, a few units
    # of roundoff of the largest value (at least 1), moves to the limit
    array = _per_point(name, value, k)
    slack = 4 * np.finfo(np.float64).eps * max(1.0, np.abs(array).max())
    possible = (array >= -slack) & (array <= largest + slack) & np.isfinite(array)
    bad = np.flatnonzero(~possible)
    if bad.size:
        limits = "nonnegative" if np.isinf(largest) else f"in [0, {largest:g}]"
        raise ValueError(
            f"{name} must be finite and {limits}, got {array[bad[:5]].tolist()} at rows "
            f"{bad[:5].tolist()}"
        )
    return np.clip(array, 0.0, largest)


def _per_point(name: str, value: Any, k: int, each: str = "θ") -> FloatArray:
    array = as_float64(name, value)
    if array.shape != (k,):
        raise ValueError(f"{name} must have shape ({k},), one value per {each}, got {array.shape}")
    return array
