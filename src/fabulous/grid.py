"""Grids of parameter values over which confidence sets are computed."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from fabulous._arrays import FloatArray, as_parameters, as_rng

__all__ = ["Grid"]


class Grid:
    """A finite set of parameter values θ₁, …, θₘ in ℝᵖ.

    Confidence sets are computed on a grid: the set of an observation x is the grid
    points θⱼ with p̂(x; θⱼ) > α. A grid is immutable.

    Parameters
    ----------
    points : array_like, shape (m, p)
        The parameter values. A 1-D array of length m is a grid in one dimension.
    names : sequence of str, optional
        One distinct name per parameter.
    weights : array_like, shape (m,), optional
        Nonnegative weights, normalized to sum to one, for example a prior's density at
        each point. They weight the set volumes and the reference of BFF.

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

    __slots__ = ("_bounds", "_names", "_points", "_shape", "_spacing", "_weights")

    def __init__(self, points: Any, *, names: Sequence[str] | None = None, weights: Any = None):
        self._points = _read_only(as_parameters("points", points))
        m, p = self._points.shape
        self._names = _check_names(names, p)
        self._weights = None if weights is None else _read_only(_check_weights(weights, m))
        self._bounds = _read_only(
            np.column_stack([self._points.min(axis=0), self._points.max(axis=0)])
        )
        self._shape: tuple[int, ...] | None = None
        self._spacing: FloatArray | None = None

    @classmethod
    def regular(
        cls, bounds: Any, n: int | Sequence[int], *, names: Sequence[str] | None = None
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

        Returns
        -------
        Grid
            A grid of prod(n) points.

        Examples
        --------
        >>> import fabulous as fab
        >>> grid = fab.Grid.regular([[0, 1], [0, 2]], n=[3, 5])
        >>> len(grid), grid.shape, grid.spacing
        (15, (3, 5), array([0.5, 0.5]))
        """
        box = np.array(bounds, dtype=np.float64)
        if box.shape == (2,):
            box = box.reshape(1, 2)
        if box.ndim != 2 or box.shape[1] != 2 or box.shape[0] == 0:
            raise ValueError(f"bounds must have shape (p, 2), got shape {box.shape}")
        if not np.isfinite(box).all() or not (box[:, 0] < box[:, 1]).all():
            raise ValueError(f"bounds must be finite with lower < upper on each axis, got {box}")
        p = box.shape[0]
        counts = np.broadcast_to(np.asarray(n), (p,)) if np.ndim(n) == 0 else np.asarray(n)
        if counts.shape != (p,) or not np.issubdtype(counts.dtype, np.integer):
            raise ValueError(f"n must be an integer or {p} integers, got {n!r}")
        if (counts < 2).any():
            raise ValueError(f"n must be at least 2 on every axis, got {n!r}")
        axes = [np.linspace(lo, hi, k) for (lo, hi), k in zip(box, counts, strict=True)]
        mesh = np.meshgrid(*axes, indexing="ij")
        grid = cls(np.stack([axis.ravel() for axis in mesh], axis=1), names=names)
        grid._bounds = _read_only(box)
        grid._shape = tuple(int(k) for k in counts)
        grid._spacing = _read_only((box[:, 1] - box[:, 0]) / (counts - 1))
        return grid

    @classmethod
    def sample(
        cls,
        dist_or_callable: Any,
        m: int,
        *,
        rng: np.random.Generator | int | None = None,
        names: Sequence[str] | None = None,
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
        if isinstance(m, bool) or not isinstance(m, int | np.integer) or m < 1:
            raise ValueError(f"m must be a positive integer, got {m!r}")
        generator = as_rng(rng)
        if type(dist_or_callable).__module__.startswith("torch"):
            drawn = _torch_sample(dist_or_callable, int(m), generator)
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
        points = as_parameters("the drawn points", drawn)
        if len(points) != m:
            raise ValueError(f"dist_or_callable returned {len(points)} points, expected {m}")
        return cls(points, names=names)

    @property
    def points(self) -> FloatArray:
        return self._points

    @property
    def names(self) -> tuple[str, ...] | None:
        return self._names

    @property
    def weights(self) -> FloatArray | None:
        return self._weights

    @property
    def bounds(self) -> FloatArray:
        return self._bounds

    @property
    def shape(self) -> tuple[int, ...] | None:
        return self._shape

    @property
    def spacing(self) -> FloatArray | None:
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


def _read_only(array: FloatArray) -> FloatArray:
    array.setflags(write=False)
    return array


def _check_names(names: Sequence[str] | None, p: int) -> tuple[str, ...] | None:
    if names is None:
        return None
    if isinstance(names, str):
        names = [names]
    names = tuple(names)
    if len(names) != p or not all(isinstance(name, str) for name in names):
        raise ValueError(f"names must be {p} strings, got {names!r}")
    if len(set(names)) != p:
        raise ValueError(f"names must be distinct, got {names!r}")
    return names


def _check_weights(weights: Any, m: int) -> FloatArray:
    array = np.array(weights, dtype=np.float64)
    if array.shape != (m,):
        raise ValueError(f"weights must have shape ({m},), got shape {array.shape}")
    if not np.isfinite(array).all() or (array < 0).any() or array.sum() <= 0:
        raise ValueError("weights must be finite and nonnegative with a positive sum")
    return array / array.sum()


def _torch_sample(distribution: Any, m: int, generator: np.random.Generator) -> Any:
    # torch.distributions take no generator, so the global PyTorch state is forked and
    # seeded from the caller's generator, which leaves the user's PyTorch state unchanged
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(generator.integers(2**63 - 1)))
        return distribution.sample((m,))
