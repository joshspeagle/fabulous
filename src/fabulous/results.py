"""Confidence sets and p-values on a grid, the results of Neyman inversion."""

import warnings
from typing import Any

import numpy as np

from fabulous import plot as plotting
from fabulous._arrays import (
    LEVEL_TOLERANCE,
    BoolArray,
    FloatArray,
    ReadOnlyArrays,
    as_float64,
    as_levels,
    blocks,
    miscoverage,
    read_only,
    user_stacklevel,
)
from fabulous._files import Saved, pack_grid, unpack_grid
from fabulous._sets import MembershipRule, SetsAtLevels
from fabulous._tables import (
    ROWS,
    Column,
    data_array,
    data_frame,
    html_table,
    parameter_names,
)
from fabulous.grid import Grid, _to_grid
from fabulous.warnings import GridWarning

__all__ = ["ConfidenceSets", "PValues"]

# a set spanning fewer grid spacings than this along an axis is too coarse to represent
# (spec §8.3, S12)
_MIN_SPACINGS = 10


def _above(pvalues: FloatArray, levels: FloatArray) -> BoolArray:
    # p̂ > α, the acceptance rule (spec §1), with α rounded so that p̂ = α is rejected at
    # levels such as 0.9, where 1 − 0.9 < 0.1, and at 2/3, where the rounded α is below 1/3:
    # p̂ of shape (..., m) gives (..., k, m)
    return np.asarray(pvalues[..., None, :] > miscoverage(levels)[:, None] + LEVEL_TOLERANCE)


def _check_pvalues(values: FloatArray) -> None:
    # a classifier may give any value, NaN included
    if values.size and not (values.min() >= 0 and values.max() <= 1):
        raise ValueError("values must be p-values in [0, 1]")


class PValues(ReadOnlyArrays, Saved):
    """Estimated p-values p̂(xᵢ; θⱼ) of each observation at each grid point.

    The confidence set at level 1 − α is R_α(x) = {θⱼ : p̂(x; θⱼ) > α}.

    Parameters
    ----------
    values : array_like, shape (n, m)
        The p-values, in [0, 1].
    grid : Grid or array_like, shape (m, p)

    Attributes
    ----------
    values : ndarray, shape (n, m)
        Read-only.
    grid : Grid

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> grid = fab.Grid.regular([0, 30], 31)
    >>> pvalues = fab.PValues(np.exp(-((grid.points.T - 15) ** 2) / 50), grid)
    >>> pvalues.values.shape
    (1, 31)
    """

    def __init__(self, values: Any, grid: Any):
        grid = _to_grid("grid", grid)
        self._assign(as_float64("values", values), grid, None)

    @classmethod
    def _owned(cls, values: FloatArray, grid: Grid, membership: MembershipRule | None) -> "PValues":
        # from an array that the new p-values own, so without a copy
        pvalues = cls.__new__(cls)
        pvalues._assign(values, grid, membership)
        return pvalues

    def _assign(self, array: FloatArray, grid: Grid, membership: MembershipRule | None) -> None:
        self.grid, self._membership = grid, membership
        if array.ndim != 2 or array.shape[1] != len(self.grid):
            raise ValueError(
                f"values must have shape (n, {len(self.grid)}), one column per grid point, "
                f"got {array.shape}"
            )
        _check_pvalues(array)
        self.values = read_only(array)

    def sets(self, level: Any) -> "ConfidenceSets":
        """The confidence sets {θⱼ : p̂(x; θⱼ) > α} at each level 1 − α.

        Parameters
        ----------
        level : float or sequence of float
            The k confidence levels, in (0, 1).

        Returns
        -------
        ConfidenceSets
            With ``mask`` of shape (n, k, m).

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([0, 30], 31)
        >>> pvalues = fab.PValues(np.exp(-((grid.points.T - 15) ** 2) / 50), grid)
        >>> pvalues.sets([0.68, 0.95]).intervals()[0, :, 0]
        array([[ 7.5, 22.5],
               [ 2.5, 27.5]])
        """
        levels = np.atleast_1d(as_levels("level", level)).copy()
        if self._membership is not None:
            self._membership.warn_budget(levels)
        return ConfidenceSets._trusted(
            _above(self.values, levels), self.grid, levels, self, self._membership
        )

    def plot(
        self, i: int = 0, *, ax: Any = None, label: str | None = None, color: Any = None
    ) -> Any:
        """Draw the p-values of observation ``i``: `fabulous.plot.pvalues`.

        Parameters
        ----------
        i : int, optional
            The observation.
        ax : matplotlib.axes.Axes, optional
            Where to draw; a new axis by default.
        label, color : optional
            The name in the legend and the color, for several curves on one axis.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import fabulous as fab
        >>> import numpy as np
        >>> grid = fab.Grid.regular([-3, 3], 61)
        >>> ax = fab.PValues(np.exp(-grid.points.T**2), grid).plot()
        """
        return plotting.pvalues(self, i, ax=ax, label=label, color=color)

    def to_frame(self) -> Any:
        """The p-values as a table with one row per observation and grid point.

        The n · m rows are ordered by observation, then by grid point. The columns are
        ``observation``, one for each parameter, with its name or θ (θ1, θ2, … for
        several), and ``pvalue``, 8 bytes each per row. ``observation`` is the index i in
        these p-values, from 0.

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
        >>> grid = fab.Grid([[0.0], [1.0]], names=["mass"])
        >>> fab.PValues([[0.3, 0.8], [0.5, 0.1]], grid).to_frame()
           observation  mass  pvalue
        0            0   0.0     0.3
        1            0   1.0     0.8
        2            1   0.0     0.5
        3            1   1.0     0.1
        """
        n, m = self.values.shape
        coordinates = (np.tile(coordinate, n) for coordinate in self.grid.points.T)
        return data_frame(
            [
                ("observation", np.repeat(np.arange(n), m)),
                *zip(parameter_names(self.grid), coordinates, strict=True),
                ("pvalue", self.values.flatten()),
            ],
            copy=False,
        )

    def to_xarray(self) -> Any:
        """The p-values as an array with named dimensions.

        On a regular grid the dimensions are ``observation`` and one for each parameter,
        with its name or θ (θ1, θ2, … for several) and its values along that axis. On any
        other grid they are ``observation`` and ``point``, and each parameter is a
        coordinate of ``point``. ``observation`` is the index i in these p-values, from 0.
        The array shares the memory of ``values`` and is read-only.

        The coordinates are floating-point numbers, so select θ with ``method="nearest"``.

        Returns
        -------
        xarray.DataArray

        Raises
        ------
        ImportError
            Without xarray, which fabulous does not install.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([[0, 30], [0, 1]], [31, 3], names=["mass", "age"])
        >>> pvalues = fab.PValues(np.linspace(0, 1, 93)[None], grid).to_xarray()
        >>> dict(pvalues.sizes)
        {'observation': 1, 'mass': 31, 'age': 3}
        >>> float(pvalues.sel(observation=0, mass=30, age=1, method="nearest"))
        1.0
        """
        return data_array("pvalue", self.values, {"observation": np.arange(len(self))}, self.grid)

    def _pack(self) -> dict[str, Any]:
        return {"values": self.values, **pack_grid(self.grid)}

    @classmethod
    def _unpack(cls, arrays: dict[str, Any]) -> "PValues":
        values = arrays["values"]
        return cls(values, unpack_grid(arrays, values.shape[-1]))

    def _repr_html_(self) -> str:
        shown = self.values[:ROWS]
        best = shown.argmax(axis=1)
        names = (f"at {name}" for name in parameter_names(self.grid))
        columns = [
            ("observation", np.arange(len(shown))),
            ("largest p-value", shown.max(axis=1)),
            *zip(names, self.grid.points[best].T, strict=True),
        ]
        return html_table(repr(self), columns, len(self))

    def __len__(self) -> int:
        return len(self.values)

    def __repr__(self) -> str:
        return f"PValues(n={len(self)}, grid={self.grid!r})"


class ConfidenceSets(SetsAtLevels):
    """Confidence sets of n observations at k levels, as masks over the points of a grid.

    Parameters
    ----------
    mask : array_like of bool, shape (n, k, m)
        Whether grid point θⱼ is in the set of observation i at level ℓ.
    grid : Grid or array_like, shape (m, p)
    levels : float or sequence of float
        The k confidence levels, in (0, 1).
    pvalues : PValues, optional
        The p-values the sets came from, on the same grid, with n rows.

    Attributes
    ----------
    mask : ndarray of bool, shape (n, k, m)
        Read-only.
    grid : Grid
    levels : ndarray, shape (k,)
    pvalues : PValues or None

    Warns
    -----
    GridWarning
        When a set touches the grid's boundary (it may be truncated), covers the whole
        grid, or spans fewer than 10 spacings of a regular grid along some axis (the grid
        is too coarse to represent it); each once, with counts. The boundary is the
        points with a coordinate at a bound of the grid that is not a bound of the
        grid's `support`, beyond which no value lies. On an irregular grid the bounds are
        those of the points, which in a sampled grid are few, so a truncated set may pass
        unflagged.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> grid = fab.Grid.regular([0, 30], 31)
    >>> mask = (np.abs(grid.points[:, 0] - 15) <= 6)[None, None, :]
    >>> sets = fab.ConfidenceSets(mask, grid, 0.9)
    >>> sets.intervals()[0, 0, 0]
    array([ 8.5, 21.5])
    >>> sets.volume  # 13 cells of width 1
    array([[13.]])
    """

    _sampled = False

    def __init__(self, mask: Any, grid: Any, levels: Any, *, pvalues: PValues | None = None):
        self._check(mask, grid, levels, pvalues)
        self._warn()

    def _check(self, mask: Any, grid: Any, levels: Any, pvalues: PValues | None) -> None:
        grid = _to_grid("grid", grid)
        levels = np.atleast_1d(as_levels("levels", levels)).copy()
        array = np.array(mask)
        if array.dtype != bool:
            raise TypeError(f"mask must be an array of bool, got dtype {array.dtype}")
        expected = (len(levels), len(grid))
        if array.ndim != 3 or array.shape[1:] != expected:
            raise ValueError(
                f"mask must have shape (n, {expected[0]}, {expected[1]}), one level per "
                f"level and one column per grid point, got {array.shape}"
            )
        if pvalues is not None:
            if not isinstance(pvalues, PValues):
                raise TypeError(f"pvalues must be a fab.PValues, got {type(pvalues).__name__}")
            same_grid = np.array_equal(pvalues.grid.points, grid.points)
            if not same_grid or len(pvalues) != len(array):
                raise ValueError(
                    f"pvalues must be on the sets' grid with one row per observation, {len(array)}"
                )
        self._assign(array, grid, levels, pvalues, None)

    @classmethod
    def _trusted(
        cls,
        mask: BoolArray,
        grid: Grid,
        levels: FloatArray,
        pvalues: PValues | None,
        membership: MembershipRule | None,
        *,
        warn: bool = True,
    ) -> "ConfidenceSets":
        # from arrays fabulous built, owned by the new sets and already checked
        sets = cls.__new__(cls)
        sets._assign(mask, grid, levels, pvalues, membership)
        if warn:
            sets._warn()
        return sets

    def _assign(
        self,
        mask: BoolArray,
        grid: Grid,
        levels: FloatArray,
        pvalues: PValues | None,
        membership: MembershipRule | None,
    ) -> None:
        self.mask, self.grid, self.levels = read_only(mask), grid, read_only(levels)
        self.pvalues, self._membership = pvalues, membership

    def _warn(self) -> None:
        cut, full = _truncating(self.grid), self.full
        touching = self.mask[..., cut].any(axis=-1) & ~full
        for count, message in (
            (touching.sum(), "touch the grid's boundary and may be truncated there"),
            (full.sum() if cut.any() else 0, "cover the whole grid, which may be truncating them"),
            (self._coarse().sum(), f"span fewer than {_MIN_SPACINGS} grid spacings along an axis"),
        ):
            if count:
                warnings.warn(
                    f"{count} of {full.size} sets {message}; a grid over a wider or finer "
                    "range represents them better",
                    GridWarning,
                    stacklevel=user_stacklevel(),
                )

    def _coarse(self) -> BoolArray:
        coarse = np.zeros(self.mask.shape[:2], dtype=bool)
        if self.grid.spacing is None:
            return coarse
        for axis, step in enumerate(self.grid.spacing):
            low, high = _extent(self.mask, self.grid.points[:, axis])
            # in whole spacings, so that a span of exactly 10 is not flagged by rounding
            coarse |= np.rint((high - low) / step) < _MIN_SPACINGS
        return coarse

    @property
    def empty(self) -> BoolArray:
        """Whether each set holds no grid point, shape (n, k).

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([0, 30], 31)
        >>> fab.ConfidenceSets(np.zeros((1, 1, 31), bool), grid, 0.9).empty
        array([[ True]])
        """
        return np.asarray(~self.mask.any(axis=-1))

    @property
    def full(self) -> BoolArray:
        """Whether each set holds every grid point, shape (n, k).

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([0, 30], 31, support=[0, 30])  # θ lies in [0, 30]
        >>> sets = fab.ConfidenceSets(np.ones((1, 1, 31), bool), grid, 0.9)
        >>> sets.full
        array([[ True]])
        """
        return np.asarray(self.mask.all(axis=-1))

    @property
    def volume(self) -> FloatArray:
        """The volume of each set, shape (n, k).

        On a regular grid it is the volume of the set's grid cells, each the box of side
        h_k centered on its point and clipped to the grid's bounds, so that it agrees with
        `intervals` for a set without holes and the whole grid has the volume of its
        bounds. On any other grid it is the set's share of the grid's weights, uniform
        when the grid has none.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([0, 30], 31, support=[0, 30])  # θ lies in [0, 30]
        >>> mask = (grid.points[:, 0] <= 12)[None, None, :]  # 12.5 after the half cell at 0
        >>> sets = fab.ConfidenceSets(mask, grid, 0.9)
        >>> sets.volume
        array([[12.5]])
        """
        if self.grid.spacing is not None:
            weights = _cells(self.grid)
        elif self.grid.weights is not None:
            weights = self.grid.weights
        else:
            return np.asarray(self.mask.mean(axis=-1), np.float64)
        # a product with a mask makes a float64 copy of it, so in blocks of observations;
        # the sum over each set, and its rounding, is that of one product
        volume = np.empty(self.mask.shape[:2])
        for rows in blocks(len(self), len(self.levels) * len(self.grid)):
            volume[rows] = self.mask[rows] @ weights
        return volume

    def intervals(self) -> FloatArray:
        """The projection of each set on each axis, shape (n, k, p, 2).

        On a regular grid it is the outer projection [min − h/2, max + h/2] over the
        set's points, with h the spacing on that axis, clipped to the grid's bounds; on
        any other grid it is the inner projection [min, max], with a `GridWarning`. An
        empty set gives NaN.

        Returns
        -------
        ndarray, shape (n, k, p, 2)
            The lower and upper end on each axis.

        Examples
        --------
        >>> import warnings
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([[0, 30], [0, 1]], [31, 3])
        >>> mask = ((np.abs(grid.points[:, 0] - 15) <= 6) & (grid.points[:, 1] == 0.5))
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore", fab.GridWarning)
        ...     sets = fab.ConfidenceSets(mask[None, None, :], grid, 0.9)
        >>> sets.intervals()[0, 0]
        array([[ 8.5 , 21.5 ],
               [ 0.25,  0.75]])
        """
        if self.grid.spacing is None:
            warnings.warn(
                "the grid is not regular, so the intervals are the inner projection "
                "[min, max] of each set's points",
                GridWarning,
                stacklevel=user_stacklevel(),
            )
        return self._projections()

    def _projections(self) -> FloatArray:
        # what `intervals` returns
        p = self.grid.dim
        result = np.empty((*self.mask.shape[:2], p, 2))
        for axis in range(p):
            low, high = _extent(self.mask, self.grid.points[:, axis])
            if self.grid.spacing is not None:
                half = self.grid.spacing[axis] / 2
                low, high = low - half, high + half
            lower, upper = self.grid.bounds[axis]
            result[..., axis, 0] = np.clip(low, lower, upper)
            result[..., axis, 1] = np.clip(high, lower, upper)
        return result

    def points(self, i: int, level: float) -> FloatArray:
        """The grid points in the set of observation i at a level.

        Parameters
        ----------
        i : int
            The observation's index.
        level : float
            One of the sets' levels.

        Returns
        -------
        ndarray, shape (s, p)
            The s grid points in the set.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([0, 30], 31)
        >>> mask = (np.abs(grid.points[:, 0] - 15) <= 6)[None, None, :]
        >>> fab.ConfidenceSets(mask, grid, 0.9).points(0, 0.9)[[0, -1], 0]
        array([ 9., 21.])
        """
        return np.asarray(self.grid.points[self.mask[i, self._level_index(level)]], np.float64)

    def to_frame(self) -> Any:
        """The sets as a table with one row for each grid point in each set.

        The columns are ``observation``, ``level``, and one for each parameter, with its
        name or θ (θ1, θ2, … for several). ``observation`` is the index i in these sets,
        from 0, so add an offset before you join the tables of several parts. A point in the
        sets of several levels has a row for each of them, and an empty set has no row. The
        rows are ordered by observation, then level, then grid point.

        There are ``mask.sum()`` rows of 8 bytes per column. A table of all n · k · m pairs
        of a set and a grid point can be much larger; `to_xarray` holds them all in one
        byte each.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ImportError
            Without pandas, which fabulous does not install.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([0, 30], 31, names=["mass"])
        >>> pvalues = fab.PValues(np.exp(-((grid.points.T - 15) ** 2) / 50), grid)
        >>> frame = pvalues.sets([0.68, 0.95]).to_frame()
        >>> frame.head(2)
           observation  level  mass
        0            0   0.68   8.0
        1            0   0.68   9.0
        >>> frame.groupby(["observation", "level"])["mass"].agg(["min", "max"]).reset_index()
           observation  level  min   max
        0            0   0.68  8.0  22.0
        1            0   0.95  3.0  27.0
        """
        i, column, point = np.nonzero(self.mask)
        coordinates = (coordinate[point] for coordinate in self.grid.points.T)
        return data_frame(
            [
                # a copy, since NumPy's three indices are views of one array of all of them
                ("observation", i.copy()),
                ("level", self.levels[column]),
                *zip(parameter_names(self.grid), coordinates, strict=True),
            ],
            copy=False,
        )

    def to_xarray(self) -> Any:
        """The masks as an array of bool with named dimensions.

        On a regular grid the dimensions are ``observation``, ``level`` and one for each
        parameter, with its name or θ (θ1, θ2, … for several) and its values along that
        axis. On any other grid they are ``observation``, ``level`` and ``point``, and each
        parameter is a coordinate of ``point``. ``observation`` is the index i in these
        sets, from 0. The array shares the memory of ``mask`` and is read-only.

        The levels and the parameters are floating-point numbers, so select them with
        ``method="nearest"``.

        Returns
        -------
        xarray.DataArray

        Raises
        ------
        ImportError
            Without xarray, which fabulous does not install.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([[0, 30], [0, 30]], 31, names=["mass", "age"])
        >>> mask = (np.abs(grid.points - 15) <= 6).all(axis=1)[None, None]
        >>> sets = fab.ConfidenceSets(mask, grid, 0.9).to_xarray()
        >>> dict(sets.sizes)
        {'observation': 1, 'level': 1, 'mass': 31, 'age': 31}
        >>> bool(sets.sel(observation=0, level=0.9, mass=10, age=20, method="nearest"))
        True
        """
        return data_array(
            "mask",
            self.mask,
            {"observation": np.arange(len(self)), "level": self.levels},
            self.grid,
        )

    def _pack(self) -> dict[str, Any]:
        packed = {"mask": self.mask, "levels": self.levels, **pack_grid(self.grid)}
        if self.pvalues is not None:
            packed["pvalues"] = self.pvalues.values
        return packed

    @classmethod
    def _unpack(cls, arrays: dict[str, Any]) -> "ConfidenceSets":
        grid = unpack_grid(arrays, arrays["mask"].shape[-1])
        pvalues = PValues(arrays["pvalues"], grid) if "pvalues" in arrays else None
        # without the warnings of new sets, as for the sets of an index
        sets = cls.__new__(cls)
        sets._check(arrays["mask"], grid, arrays["levels"], pvalues)
        return sets

    def __len__(self) -> int:
        return len(self.mask)

    def __repr__(self) -> str:
        levels = ", ".join(f"{level:g}" for level in self.levels)
        return f"ConfidenceSets(n={len(self)}, levels=[{levels}], grid={self.grid!r})"

    @property
    def _dim(self) -> int:
        return self.grid.dim

    def _names(self) -> tuple[str, ...] | None:
        return self.grid.names

    def _sizes(self) -> list[Column]:
        return [("volume", self.volume)]

    def _drawn(self, i: int) -> tuple[Grid, BoolArray, Any]:
        return self.grid, self.mask[i], self.mask[i].sum(axis=0)

    def _subset(self, rows: Any, columns: Any) -> "ConfidenceSets":
        # rows None keeps every observation, and the membership as it is
        membership, pvalues = self._membership, self.pvalues
        if rows is not None:
            membership = None if membership is None else membership[rows]
            if pvalues is not None:
                pvalues = PValues._owned(pvalues.values[rows], self.grid, membership)
        return ConfidenceSets._trusted(
            self.mask[slice(None) if rows is None else rows][:, columns],
            self.grid,
            self.levels[columns],
            pvalues,
            membership,
            warn=False,
        )


def _truncating(grid: Grid) -> BoolArray:
    # the grid points at a bound of the grid that is not a bound of the support, beyond
    # which a set could continue; a NaN bound equals no point
    open_bounds = np.where(grid.bounds == grid.support, np.nan, grid.bounds)
    return np.asarray(_at_bound(grid.points, open_bounds).any(axis=1))


def _at_bound(points: FloatArray, bounds: FloatArray) -> BoolArray:
    # (m, p): whether each coordinate of each point is at its axis's lower or upper bound
    return np.asarray((points == bounds[:, 0]) | (points == bounds[:, 1]))


def _cells(grid: Grid) -> FloatArray:
    # the volume of each point's cell on a regular grid, the box of side h_k centered on
    # it, halved on each axis where the point is at a bound: they sum to the bounds' volume
    spacing = np.asarray(grid.spacing)
    return np.asarray(
        np.prod(np.where(_at_bound(grid.points, grid.bounds), spacing / 2, spacing), axis=1)
    )


def _extent(mask: BoolArray, coordinate: FloatArray) -> tuple[FloatArray, FloatArray]:
    # the smallest and largest coordinate over each set's points, NaN for an empty set
    values = np.broadcast_to(coordinate, mask.shape)
    low = np.min(values, axis=-1, where=mask, initial=np.inf)
    high = np.max(values, axis=-1, where=mask, initial=-np.inf)
    empty = np.isinf(low)
    return np.where(empty, np.nan, low), np.where(empty, np.nan, high)
