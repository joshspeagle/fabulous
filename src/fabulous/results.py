"""Confidence sets and p-values on a grid, the results of Neyman inversion."""

import warnings
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from fabulous._arrays import (
    FloatArray,
    as_float64,
    as_levels,
    as_parameters,
    read_only,
    user_stacklevel,
)
from fabulous.grid import Grid, _as_grid
from fabulous.warnings import GridWarning

__all__ = ["ConfidenceSets", "PValues"]

# a set spanning fewer grid spacings than this along an axis is too coarse to represent
# (spec §8.3, S12)
_MIN_SPACINGS = 10

BoolArray = npt.NDArray[np.bool_]


class Membership(Protocol):
    # whether θᵢ (n, p) is in the set of observation i at each level, (n, k), decided by
    # the observations' own statistic and calibrator; indexing selects observations
    def __call__(self, theta: FloatArray, levels: FloatArray, rng: Any) -> BoolArray: ...

    def __getitem__(self, rows: Any) -> "Membership": ...


def above(pvalues: FloatArray, levels: FloatArray) -> BoolArray:
    # p̂ > α, the acceptance rule (spec §1): p̂ of shape (..., m) gives (..., k, m)
    return np.asarray(pvalues[..., None, :] > (1 - levels)[:, None])


class PValues:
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
    >>> sets = pvalues.sets([0.68, 0.95])
    >>> sets.intervals()[0, :, 0]
    array([[ 7.5, 22.5],
           [ 2.5, 27.5]])
    """

    def __init__(self, values: Any, grid: Any):
        self.grid = _as_grid("grid", grid)
        array = as_float64("values", values)
        if array.ndim != 2 or array.shape[1] != len(self.grid):
            raise ValueError(
                f"values must have shape (n, {len(self.grid)}), one column per grid point, "
                f"got {array.shape}"
            )
        if not (array.min() >= 0 and array.max() <= 1):
            raise ValueError("values must be p-values in [0, 1]")
        self.values = read_only(array)
        self._membership: Membership | None = None

    def sets(self, level: Any) -> "ConfidenceSets":
        """The confidence sets {θⱼ : p̂(x; θⱼ) > α} at each level 1 − α.

        Parameters
        ----------
        level : float or sequence of float
            Confidence levels in (0, 1).

        Returns
        -------
        ConfidenceSets
            With ``mask`` of shape (n, k), k the number of levels, by m.
        """
        levels = np.atleast_1d(as_levels("level", level)).copy()
        return ConfidenceSets._trusted(
            above(self.values, levels), self.grid, levels, self, self._membership
        )

    def __len__(self) -> int:
        return len(self.values)

    def __repr__(self) -> str:
        return f"PValues(n={len(self)}, grid={self.grid!r})"


class ConfidenceSets:
    """Confidence sets of n observations at k levels, as masks over the points of a grid.

    Parameters
    ----------
    mask : array_like of bool, shape (n, k, m)
        Whether grid point θⱼ is in the set of observation i at level ℓ.
    grid : Grid or array_like, shape (m, p)
    levels : float or sequence of float
        The k confidence levels, in (0, 1).
    pvalues : PValues, optional
        The p-values the sets came from.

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
        is too coarse to represent it); each once, with counts.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> grid = fab.Grid.regular([0, 30], 31)
    >>> mask = (np.abs(grid.points[:, 0] - 15) <= 6)[None, None, :]
    >>> sets = fab.ConfidenceSets(mask, grid, 0.9)
    >>> sets.intervals()[0, 0, 0]
    array([ 8.5, 21.5])
    >>> sets.volume  # 13 of 31 points of a grid of length 30
    array([[12.58064516]])
    """

    def __init__(self, mask: Any, grid: Any, levels: Any, *, pvalues: PValues | None = None):
        grid = _as_grid("grid", grid)
        levels = np.atleast_1d(as_levels("levels", levels)).copy()
        array = np.array(mask, dtype=bool)
        expected = (len(levels), len(grid))
        if array.ndim != 3 or array.shape[1:] != expected:
            raise ValueError(
                f"mask must have shape (n, {expected[0]}, {expected[1]}), one level per "
                f"level and one column per grid point, got {array.shape}"
            )
        self._assign(array, grid, levels, pvalues, None)
        self._warn()

    @classmethod
    def _trusted(
        cls,
        mask: BoolArray,
        grid: Grid,
        levels: FloatArray,
        pvalues: PValues | None,
        membership: Membership | None,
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
        membership: Membership | None,
    ) -> None:
        self.mask, self.grid, self.levels = read_only(mask), grid, read_only(levels)
        self.pvalues, self._membership = pvalues, membership

    def _warn(self) -> None:
        full = self.full
        touching = self.mask[..., _on_boundary(self.grid)].any(axis=-1) & ~full
        for count, message in (
            (touching.sum(), "touch the grid's boundary and may be truncated there"),
            (full.sum(), "cover the whole grid, which may be truncating them"),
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
            coarse |= (high - low) / step < _MIN_SPACINGS
        return coarse

    @property
    def empty(self) -> BoolArray:
        """Whether each set holds no grid point, shape (n, k)."""
        return np.asarray(~self.mask.any(axis=-1))

    @property
    def full(self) -> BoolArray:
        """Whether each set holds every grid point, shape (n, k)."""
        return np.asarray(self.mask.all(axis=-1))

    @property
    def volume(self) -> FloatArray:
        """The share of the grid's weight in each set, shape (n, k).

        The weights are uniform when the grid has none; for a regular grid the share is
        multiplied by the volume of the grid's bounds.
        """
        weights = self.grid.weights
        share = self.mask.mean(axis=-1) if weights is None else self.mask @ weights
        if self.grid.spacing is not None:
            share = share * np.prod(np.diff(self.grid.bounds, axis=1))
        return np.asarray(share, np.float64)

    def intervals(self) -> FloatArray:
        """The projection of each set on each axis, shape (n, k, p, 2).

        On a regular grid it is the outer projection [min − h/2, max + h/2] over the
        set's points, with h the spacing on that axis, clipped to the grid's bounds; on
        any other grid it is the inner projection [min, max], with a `GridWarning`. An
        empty set gives NaN.

        Returns
        -------
        ndarray, shape (n, k, p, 2)
        """
        p = self.grid.dim
        result = np.empty((*self.mask.shape[:2], p, 2))
        if self.grid.spacing is None:
            warnings.warn(
                "the grid is not regular, so the intervals are the inner projection "
                "[min, max] of each set's points",
                GridWarning,
                stacklevel=user_stacklevel(),
            )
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
        """The grid points in the set of observation i at a level, shape (s, p)."""
        return np.asarray(self.grid.points[self.mask[i, self._level_index(level)]], np.float64)

    def at(self, level: float) -> "ConfidenceSets":
        """The sets at one level: ``mask`` of shape (n, 1, m)."""
        return self._subset(None, [self._level_index(level)])

    def contains(self, theta: Any, *, rng: np.random.Generator | int | None = None) -> BoolArray:
        """Whether θᵢ is in the set of observation i at each level, shape (n, k).

        Membership is decided by evaluating the statistic and the calibrator at θᵢ
        itself, never at the nearest grid point (spec §2.6).

        Parameters
        ----------
        theta : array_like, shape (n, p)
            One parameter value per observation.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic.

        Returns
        -------
        ndarray of bool, shape (n, k)

        Raises
        ------
        TypeError
            For sets that were not built by a calibrator.
        """
        if self._membership is None:
            raise TypeError(
                "these sets were not built by a calibrator, so membership off the grid is "
                "unknown; use Calibrator.confidence_sets"
            )
        theta_array = as_parameters("theta", theta, dim=self.grid.dim)
        if len(theta_array) != len(self):
            raise ValueError(
                f"theta must have one row per observation, {len(self)}, got {len(theta_array)}"
            )
        return self._membership(theta_array, self.levels, rng)

    def __getitem__(self, index: Any) -> "ConfidenceSets":
        rows = np.arange(len(self))[index]
        return self._subset(np.atleast_1d(rows), slice(None))

    def __len__(self) -> int:
        return int(self.mask.shape[0])

    def __repr__(self) -> str:
        levels = ", ".join(f"{level:g}" for level in self.levels)
        return f"ConfidenceSets(n={len(self)}, levels=[{levels}], grid={self.grid!r})"

    def _level_index(self, level: float) -> int:
        matches = np.flatnonzero(np.isclose(self.levels, level, rtol=0, atol=1e-12))
        if not matches.size:
            held = ", ".join(f"{value:g}" for value in self.levels)
            raise ValueError(f"level {level:g} is not among these sets' levels, {held}")
        return int(matches[0])

    def _subset(self, rows: Any, columns: Any) -> "ConfidenceSets":
        # rows None keeps every observation, and the membership as it is
        membership, pvalues = self._membership, self.pvalues
        if rows is not None:
            membership = None if membership is None else membership[rows]
            if pvalues is not None:
                pvalues = PValues(pvalues.values[rows], self.grid)
                pvalues._membership = membership
        return ConfidenceSets._trusted(
            self.mask[slice(None) if rows is None else rows][:, columns],
            self.grid,
            self.levels[columns],
            pvalues,
            membership,
            warn=False,
        )


def _on_boundary(grid: Grid) -> BoolArray:
    # the grid points with a coordinate at the grid's lower or upper bound
    points, bounds = grid.points, grid.bounds
    return np.asarray(((points == bounds[:, 0]) | (points == bounds[:, 1])).any(axis=1))


def _extent(mask: BoolArray, coordinate: FloatArray) -> tuple[FloatArray, FloatArray]:
    # the smallest and largest coordinate over each set's points, NaN for an empty set
    values = np.broadcast_to(coordinate, mask.shape)
    low = np.min(values, axis=-1, where=mask, initial=np.inf)
    high = np.max(values, axis=-1, where=mask, initial=-np.inf)
    empty = np.isinf(low)
    return np.where(empty, np.nan, low), np.where(empty, np.nan, high)
