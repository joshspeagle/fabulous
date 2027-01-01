"""Grids of parameter values over which confidence sets are computed."""

import copy
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from fabulous._arrays import (
    FloatArray,
    ReadOnlyArrays,
    as_float64,
    as_parameters,
    as_rng,
    column_names,
    from_package,
    positive_int,
    read_only,
    user_stacklevel,
)
from fabulous._torch import torch_seeded
from fabulous.warnings import GridWarning

__all__ = ["Grid"]


class Grid(ReadOnlyArrays):
    """A finite set of parameter values θ₁, …, θₘ in ℝᵖ.

    Confidence sets are computed on a grid: the set of an observation x is the grid
    points θⱼ with p̂(x; θⱼ) > α. A grid is immutable.

    Parameters
    ----------
    points : array_like, shape (m, p)
        The parameter values. A 1-D array of length m is a grid in one dimension.
    names : sequence of str, optional
        One distinct name per parameter; by default the column names of a data frame.
    weights : array_like, shape (m,), optional
        Nonnegative weights, normalized to sum to one, for example a prior's density at
        each point. They weight the set volumes and the reference of BFF.
    support : array_like, shape (p, 2), optional
        The lower and upper bound of each parameter's possible values, which may be
        infinite and must contain the points; a pair for p = 1. A bound of the grid is a
        bound of the support when the two are equal, exactly. Unbounded by default.

    Attributes
    ----------
    points : ndarray, shape (m, p)
        The parameter values, float64, read-only.
    names : tuple of str or None
    weights : ndarray, shape (m,), or None
        Read-only, summing to one.
    bounds : ndarray, shape (p, 2)
        The lower and upper bound of each parameter: those given to `regular`, otherwise
        the range of the points.
    support : ndarray, shape (p, 2)
        The bounds of each parameter's possible values, −∞ and ∞ when not given.
    shape : tuple of int or None
        For a regular grid, the number of points along each axis.
    spacing : ndarray, shape (p,), or None
        For a regular grid, the distance h between neighboring points along each axis.

    Examples
    --------
    >>> import fabulous as fab
    >>> grid = fab.Grid([[0.0, 1.0], [2.0, 3.0]], names=["mu", "sigma"])
    >>> len(grid), grid.dim
    (2, 2)
    >>> grid.bounds
    array([[0., 2.],
           [1., 3.]])
    """

    __slots__ = ("_bounds", "_names", "_points", "_shape", "_spacing", "_support", "_weights")

    def __init__(
        self,
        points: Any,
        *,
        names: Sequence[str] | None = None,
        weights: Any = None,
        support: Any = None,
    ):
        array = as_parameters("points", points)
        names = _frame_names(points) if names is None else names
        bounds = np.column_stack([array.min(axis=0), array.max(axis=0)])
        self._set(array, names, weights, bounds, support)

    def _set(
        self,
        points: FloatArray,
        names: Sequence[str] | None,
        weights: Any,
        bounds: FloatArray,
        support: Any,
        shape: tuple[int, ...] | None = None,
        spacing: FloatArray | None = None,
    ) -> None:
        m, p = points.shape
        self._points = read_only(points)
        self._names = _check_names(names, p)
        self._weights = None if weights is None else read_only(_check_weights(weights, m))
        self._bounds = read_only(bounds)
        self._support = read_only(_check_support(support, bounds))
        self._shape = shape
        self._spacing = None if spacing is None else read_only(spacing)

    @classmethod
    def regular(
        cls,
        bounds: Any,
        n: int | Sequence[int],
        *,
        names: Sequence[str] | None = None,
        support: Any = None,
    ) -> "Grid":
        """A Cartesian product of equally spaced values, including both bounds.

        Along axis k the values are ``lo_k + i * h_k`` for i = 0, …, n_k − 1, with
        spacing ``h_k = (hi_k - lo_k) / (n_k - 1)``. Points are ordered with the last
        axis varying fastest, so ``points.reshape(*shape, p)`` is the mesh.

        Parameters
        ----------
        bounds : array_like, shape (p, 2)
            The lower and upper bound of each parameter; a pair for p = 1.
        n : int or sequence of int
            The number of values per axis, at least 2: one for all axes or one per axis.
        names : sequence of str, optional
            One distinct name per parameter.
        support : array_like, shape (p, 2), optional
            The bounds of each parameter's possible values, as for `Grid`.

        Returns
        -------
        Grid
            A grid of prod(n) points.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([[0, 1], [0, 2]], n=[3, 5])
        >>> len(grid), grid.shape, grid.spacing
        (15, (3, 5), array([0.5, 0.5]))
        >>> fab.Grid.regular([0, 5], 51, support=[0, np.inf]).support  # θ ≥ 0
        array([[ 0., inf]])
        """
        box = _as_box("bounds", bounds)
        if box.ndim != 2 or box.shape[1] != 2 or box.shape[0] == 0:
            raise ValueError(f"bounds must have shape (p, 2), got shape {box.shape}")
        if not np.isfinite(box).all() or not (box[:, 0] < box[:, 1]).all():
            raise ValueError(f"bounds must be finite with lower < upper on each axis, got {box}")
        p = box.shape[0]
        counts = np.asarray(n)
        counts = np.full(p, counts) if counts.ndim == 0 else counts
        if counts.shape != (p,) or not np.issubdtype(counts.dtype, np.integer):
            raise ValueError(f"n must be an integer or {p} integers, got {n!r}")
        if (counts < 2).any():
            raise ValueError(f"n must be at least 2 on every axis, got {n!r}")
        axes = [np.linspace(lo, hi, k) for (lo, hi), k in zip(box, counts, strict=True)]
        points = np.stack(np.meshgrid(*axes, indexing="ij", copy=False), axis=-1).reshape(-1, p)
        grid = cls.__new__(cls)
        spacing = (box[:, 1] - box[:, 0]) / (counts - 1)
        grid._set(points, names, None, box, support, tuple(int(k) for k in counts), spacing)
        return grid

    @classmethod
    def sample(
        cls,
        dist_or_callable: Any,
        m: int,
        *,
        rng: np.random.Generator | int | None = None,
        names: Sequence[str] | None = None,
        support: Any = None,
    ) -> "Grid":
        """A grid of m points drawn from a distribution, such as a prior.

        Parameters
        ----------
        dist_or_callable : distribution or callable
            One of: an object with ``sample(m, *, rng)``, such as the priors of
            `fab.examples`; a SciPy frozen distribution, with ``rvs``; a PyTorch
            distribution, such as an `sbi` prior; or a callable ``f(m, rng)``.
            Each returns m points, shape (m, p) or (m,).
        m : int
            The number of points, at least 1.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness; the same value gives the same grid.
        names : sequence of str, optional
            One distinct name per parameter.
        support : array_like, shape (p, 2), optional
            The bounds of each parameter's possible values, as for `Grid`; a discrete
            distribution can draw them.

        Returns
        -------
        Grid
            A grid of m points, unweighted, whose bounds are the range of the points.

        Examples
        --------
        >>> import fabulous as fab
        >>> from scipy import stats
        >>> grid = fab.Grid.sample(stats.norm(0, 1), 100, rng=0)
        >>> grid.points.shape
        (100, 1)
        """
        m = positive_int("m", m)
        generator = as_rng("rng", rng)
        if from_package(dist_or_callable, "torch") and hasattr(dist_or_callable, "sample"):
            with torch_seeded(generator):
                drawn = dist_or_callable.sample((m,))
        elif hasattr(dist_or_callable, "rvs"):
            drawn = dist_or_callable.rvs(size=m, random_state=generator)
        elif hasattr(dist_or_callable, "sample"):
            drawn = dist_or_callable.sample(m, rng=generator)
        elif callable(dist_or_callable):
            drawn = dist_or_callable(m, generator)
        else:
            raise TypeError(
                "dist_or_callable must have sample(m, *, rng), be a SciPy frozen distribution, "
                f"a PyTorch distribution or a callable f(m, rng), got {type(dist_or_callable)}"
            )
        if m == 1 and np.ndim(drawn) == 1:  # a single multivariate draw, its m axis squeezed
            drawn = drawn[None]
        grid = cls(drawn, names=names, support=support)
        if len(grid) != m:
            raise ValueError(f"dist_or_callable returned {len(grid)} points, expected {m}")
        return grid

    @property
    def points(self) -> FloatArray:
        """The parameter values, shape (m, p), float64, read-only."""
        return self._points

    @property
    def names(self) -> tuple[str, ...] | None:
        """The parameter names, one per axis, or None."""
        return self._names

    @property
    def weights(self) -> FloatArray | None:
        """The weights of the points, shape (m,), summing to one, or None."""
        return self._weights

    @property
    def bounds(self) -> FloatArray:
        """The lower and upper bound of each parameter, shape (p, 2)."""
        return self._bounds

    @property
    def support(self) -> FloatArray:
        """The bounds of each parameter's possible values, shape (p, 2)."""
        return self._support

    @property
    def shape(self) -> tuple[int, ...] | None:
        """The number of points along each axis of a regular grid, or None."""
        return self._shape

    @property
    def spacing(self) -> FloatArray | None:
        """The distance between neighboring points along each axis, shape (p,), or None."""
        return self._spacing

    @property
    def dim(self) -> int:
        """The number of parameters p."""
        return int(self._points.shape[1])

    def __len__(self) -> int:
        return int(self._points.shape[0])

    def __repr__(self) -> str:
        kind = f"regular {self._shape}" if self._shape is not None else f"{len(self)} points"
        names = "" if self._names is None else f", names={list(self._names)}"
        weighted = "" if self._weights is None else ", weighted"
        return f"Grid({kind}, dim={self.dim}{names}{weighted})"


def _check_names(names: Sequence[str] | None, p: int) -> tuple[str, ...] | None:
    if names is None:
        return None
    if isinstance(names, str):
        names = [names]
    names = tuple(names)
    if not all(isinstance(name, str) for name in names):
        raise TypeError(f"names must be strings, got {names!r}")
    if len(names) != p:
        raise ValueError(f"names must be {p} strings, got {names!r}")
    if len(set(names)) != p:
        raise ValueError(f"names must be distinct, got {names!r}")
    return names


def _distinct(names: tuple[str, ...] | None) -> tuple[str, ...] | None:
    # repeated column names do not tell the parameters apart, so they are none
    return names if names and len(set(names)) == len(names) else None


def _frame_names(points: Any) -> tuple[str, ...] | None:
    return _distinct(column_names(points))


def _named(grid: Grid, names: tuple[str, ...]) -> Grid:
    # the same grid with names, which shares its read-only arrays
    named = copy.copy(grid)
    named._names = names
    return named


def _as_box(name: str, value: Any) -> FloatArray:
    # a lower and an upper bound per axis, shape (p, 2); a pair is one axis
    box = as_float64(name, value)
    return box.reshape(1, 2) if box.shape == (2,) else box


def _check_support(support: Any, bounds: FloatArray) -> FloatArray:
    if support is None:
        return np.full(bounds.shape, [-np.inf, np.inf])
    box = _as_box("support", support)
    if box.shape != bounds.shape:
        raise ValueError(
            f"support must have shape {bounds.shape} (a pair for one parameter), "
            f"got shape {np.shape(support)}"
        )
    # a NaN fails the comparison, so it is refused too
    if not ((box[:, 0] <= bounds[:, 0]) & (bounds[:, 1] <= box[:, 1])).all():
        raise ValueError(f"support must contain the grid's bounds {bounds.tolist()}, got {box}")
    return box


def _check_weights(weights: Any, m: int) -> FloatArray:
    array = as_float64("weights", weights)
    if array.shape != (m,):
        raise ValueError(f"weights must have shape ({m},), got shape {array.shape}")
    if not np.isfinite(array).all() or (array < 0).any() or array.max() <= 0:
        raise ValueError("weights must be finite and nonnegative with a positive sum")
    array = array / array.max()  # scaling first keeps the sum of finite weights finite
    return array / array.sum()


def _to_grid(name: str, value: Any) -> Grid:
    if isinstance(value, Grid):
        return value
    return Grid(as_parameters(name, value), names=_frame_names(value))


def _as_grid(name: str, value: Any) -> Grid:
    # for a call in which nothing else says how many points the grid should have
    grid = _to_grid(name, value)
    if isinstance(value, tuple) and np.shape(value) == (2,) and value[0] < value[1]:
        argument = "the grid" if name == "grid" else name
        warnings.warn(
            f"{argument} {value} is read as two parameter values; for the range between them pass "
            f"fab.Grid.regular({value}, n), with n points, and for the two values a list",
            GridWarning,
            stacklevel=user_stacklevel(),
        )
    return grid
