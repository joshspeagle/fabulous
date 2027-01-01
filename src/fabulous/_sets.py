import abc
import math
from collections.abc import Sequence
from typing import Any, ClassVar, Protocol, TypeVar, cast

import numpy as np

from fabulous import plot as plotting
from fabulous._arrays import (
    LEVEL_TOLERANCE,
    BoolArray,
    FloatArray,
    ReadOnlyArrays,
    as_levels,
    symbols,
)
from fabulous._files import Saved
from fabulous._tables import ROWS, Column, html_table, interval_text

_SetsT = TypeVar("_SetsT", bound="SetsAtLevels")


class MembershipRule(Protocol):
    # whether θᵢ (n, p) is in the set of observation i at each level, (n, k), decided by
    # the observations' own statistic and calibrator; indexing selects observations
    def __call__(self, theta: FloatArray, levels: FloatArray, rng: Any) -> BoolArray: ...

    def __getitem__(self, rows: Any) -> "MembershipRule": ...

    # θ as an array (n, p), checked against the calibration's
    def parameters(self, theta: Any) -> FloatArray: ...

    # how many rows of θ (n, p) were among the calibration's (the data-reuse check, §11.3)
    def shared(self, theta: FloatArray) -> int: ...

    # the calibration budget's warning at levels requested after fitting (spec §7.7)
    def warn_budget(self, levels: FloatArray) -> None: ...


class SetsAtLevels(ReadOnlyArrays, Saved):
    # the sets of n observations at k levels, however they are described
    levels: FloatArray
    _membership: MembershipRule | None
    # whether they are described by draws from them, else on a grid
    _sampled: ClassVar[bool]

    @abc.abstractmethod
    def __len__(self) -> int: ...

    # the sets of some observations, all for None, at some levels
    @abc.abstractmethod
    def _subset(self: _SetsT, rows: Any, columns: Any) -> _SetsT: ...

    # the number p of parameters
    @property
    @abc.abstractmethod
    def _dim(self) -> int: ...

    @abc.abstractmethod
    def _names(self) -> tuple[str, ...] | None: ...

    # the range of each set on each axis, (n, k, p, 2)
    @abc.abstractmethod
    def _projections(self) -> FloatArray: ...

    # the columns of the notebook's table between the level and the intervals, (n, k) each
    @abc.abstractmethod
    def _sizes(self) -> list[Column]: ...

    # the sets of observation i for a plot: a grid of m points, whether each level's set holds
    # each point, (k, m), and the number of levels whose set holds it, (m,)
    @abc.abstractmethod
    def _drawn(self, i: int) -> tuple[Any, BoolArray, Any]: ...

    def at(self: _SetsT, level: float) -> _SetsT:
        """The sets at one of their levels.

        Parameters
        ----------
        level : float
            One of the sets' levels.

        Returns
        -------
        ConfidenceSets or SampledSets
            Of the same class, for the n observations and one level.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([0, 30], 31)
        >>> pvalues = fab.PValues(np.exp(-((grid.points.T - 15) ** 2) / 50), grid)
        >>> pvalues.sets([0.68, 0.95]).at(0.95).mask.shape
        (1, 1, 31)
        """
        return self._subset(None, [self._level_index(level)])

    def contains(self, theta: Any, *, rng: np.random.Generator | int | None = None) -> BoolArray:
        """Whether θᵢ is in the set of observation i at each level, shape (n, k).

        Membership is decided by evaluating the statistic and the calibrator at θᵢ
        itself, as they were when the sets were built, never at the nearest grid point
        or member.

        Parameters
        ----------
        theta : array_like, shape (n, p)
            One parameter value per observation.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic. By default `SampledSets` use
            the draws with which they were described, and `ConfidenceSets` new ones.

        Returns
        -------
        ndarray of bool, shape (n, k)

        Raises
        ------
        TypeError
            For sets without a calibrator: those built from a mask or from p-values, or
            loaded from a file.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(2000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(fab.Waldo(model.posterior), levels=0.9, random_state=2)
        >>> calibrator = calibrator.fit(theta, x)
        >>> sets = calibrator.confidence_sets(fab.Grid.regular([-4, 4], 161), [[0.0]], 0.9)
        >>> sets.contains([[0.013]], rng=3)
        array([[ True]])
        """
        if self._membership is None:
            raise TypeError(
                "these sets have no calibrator: they were built from a mask or p-values, or "
                "loaded from a file; use Calibrator.contains"
            )
        theta_array = self._membership.parameters(theta)
        if len(theta_array) != len(self):
            raise ValueError(
                f"theta must have one row per observation, {len(self)}, got {len(theta_array)}"
            )
        return self._membership(theta_array, self.levels, rng)

    def plot(
        self,
        i: int = 0,
        *,
        subset: Sequence[int | str] | None = None,
        points: Any = None,
        ax: Any = None,
    ) -> Any:
        """Draw the sets of observation ``i`` at all their levels: `fabulous.plot.sets`.

        Parameters
        ----------
        i : int, optional
            The observation.
        subset : sequence of int or str, optional
            The parameters to draw, by index or by name; by default all of them.
        points : array_like, shape (m, p), optional
            Parameter values to mark, such as the true one, with all the parameters.
        ax : matplotlib.axes.Axes or array of Axes, optional
            Where to draw: an axis for one or two parameters, and a (k, k) array of axes for
            k > 2 of them; new ones by default.

        Returns
        -------
        matplotlib.axes.Axes, or a (k, k) array of Axes for k > 2 parameters drawn

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([-3, 3], 61)
        >>> ax = fab.ConfidenceSets((abs(grid.points.T) <= 1)[None], grid, 0.9).plot()
        """
        return plotting.sets(cast(Any, self), i, subset=subset, points=points, ax=ax)

    def _repr_html_(self) -> str:
        k = len(self.levels)
        shown = self[: math.ceil(ROWS / k)]
        intervals = shown._projections()
        n, _, p, _ = intervals.shape
        texts = (
            [interval_text(interval, self._sampled) for interval in column.reshape(-1, 2)]
            for column in np.moveaxis(intervals, 2, 0)
        )
        columns = [
            ("observation", np.repeat(np.arange(n), k)),
            ("level", np.tile(self.levels, n)),
            *((name, values.ravel()) for name, values in shown._sizes()),
            *zip(self._names() or symbols("θ", p), texts, strict=True),
        ]
        return html_table(repr(self), columns, len(self) * k)

    def __getitem__(self: _SetsT, index: Any) -> _SetsT:
        rows = np.arange(len(self))[index]
        return self._subset(np.atleast_1d(rows), slice(None))

    def _one_level(self: _SetsT, level: float | None) -> _SetsT:
        # these sets at a level of theirs, or at their only one when none is given
        if level is None:
            if len(self.levels) > 1:
                raise ValueError(
                    f"level is required for sets of several levels, one of {self.levels.tolist()}"
                )
            return self
        return self.at(level)

    def _level_index(self, level: float) -> int:
        level = as_levels("level", level).item()
        matches = np.flatnonzero(np.isclose(self.levels, level, rtol=0, atol=LEVEL_TOLERANCE))
        if not matches.size:
            held = ", ".join(f"{value:g}" for value in self.levels)
            raise ValueError(f"level {level:g} is not among these sets' levels, {held}")
        return int(matches[0])
