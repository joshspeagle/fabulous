import abc
import math
import os
from typing import Any

import numpy as np

from fabulous._arrays import as_float64, read_only
from fabulous.grid import Grid

# the number of the layout that `save` writes. A change to the entries of a file adds one, and
# `load` then converts the files of the lower numbers or refuses them
_FORMAT = 1

# the only classes that a file can name
_CLASSES = (
    "ConfidenceSets",
    "SampledSets",
    "PValues",
    "CoverageReport",
    "PowerReport",
    "ExpectedCoverageReport",
)


class Saved(abc.ABC):
    # a result that `save` writes as arrays and `load` builds again
    __slots__ = ()

    @abc.abstractmethod
    def _pack(self) -> dict[str, Any]: ...

    @classmethod
    @abc.abstractmethod
    def _unpack(cls, arrays: dict[str, Any]) -> Any: ...

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the result to a file that `fabulous.load` reads.

        The file is a compressed ``.npz`` of NumPy arrays without pickled objects. It holds
        the arrays, the levels, the parameter names and the grid, if any, with its weights
        and support. It does not hold the calibrator or the observations, so sets loaded from
        it cannot evaluate `ConfidenceSets.contains`. A regular grid is stored as its
        bounds and shape, from which `fabulous.load` builds its points.

        Parameters
        ----------
        path : str or path-like
            The file's exact name; no extension is added. A file of that name is
            overwritten.

        Examples
        --------
        >>> import os, tempfile
        >>> import fabulous as fab
        >>> report = fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.85, 0.6], [0.95, 0.8], 0.9)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = os.path.join(folder, "coverage.npz")
        ...     report.save(path)
        ...     loaded = fab.load(path)
        >>> loaded.estimate
        array([0.9, 0.7])
        """
        # a user's subclass is saved as its parent
        name = next(cls.__name__ for cls in type(self).__mro__ if cls.__name__ in _CLASSES)
        arrays = {"format": _FORMAT, "class": name, **self._pack()}
        # so that `load` finds an optional entry that damage has hidden
        arrays["entries"] = [*arrays, "entries"]
        # an open file, since NumPy adds an extension to a name without one
        with open(path, "wb") as file:
            np.savez_compressed(file, **arrays)


def load(path: str | os.PathLike[str]) -> Any:
    """Read a result written by its ``save`` method.

    Loading runs no code from the file, so a file from someone else is safe to open.

    Parameters
    ----------
    path : str or path-like

    Returns
    -------
    ConfidenceSets, SampledSets, PValues, CoverageReport, PowerReport or ExpectedCoverageReport
        The class of the saved result, with equal arrays, levels, names and grid.

    Raises
    ------
    ValueError
        For a file that ``save`` did not write, a damaged file, or one written by a later
        version of fabulous in a format that this version does not know.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> import fabulous as fab
    >>> grid = fab.Grid.regular([0, 30], 31, names=["mass"])
    >>> pvalues = fab.PValues(np.exp(-((grid.points.T - 15) ** 2) / 50), grid)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = os.path.join(folder, "sets.npz")
    ...     pvalues.sets([0.68, 0.95]).save(path)
    ...     sets = fab.load(path)
    >>> sets
    ConfidenceSets(n=1, levels=[0.68, 0.95], grid=Grid(regular (31,), dim=1, names=['mass']))
    """
    # here, since the package imports this module
    import fabulous

    with open(path, "rb") as file:
        try:
            with np.lib.npyio.NpzFile(file, allow_pickle=False) as archive:
                number = int(archive["format"])
                if number == _FORMAT:
                    arrays = {name: np.asarray(archive[name]) for name in archive.files}
                    if set(arrays) != set(arrays["entries"].tolist()):
                        raise ValueError("its entries are not those that were saved")
                    name = str(arrays["class"])
                    if name not in _CLASSES:
                        raise ValueError(f"it holds a {name!r}")
                    return getattr(fabulous, name)._unpack(arrays)
        # NumPy, zipfile and Python's parser raise errors of many classes for a damaged file
        except Exception as error:
            raise ValueError(
                f"{os.fspath(path)} cannot be read as a result saved by fabulous ({error})"
            ) from error
    raise ValueError(
        f"{os.fspath(path)} has format {number}, and this version of fabulous reads format "
        f"{_FORMAT}; upgrade fabulous"
    )


def pack_names(names: tuple[str, ...] | None) -> dict[str, Any]:
    return {} if names is None else {"names": np.array(names, dtype=str)}


def unpack_names(arrays: dict[str, Any]) -> list[str] | None:
    return arrays["names"].tolist() if "names" in arrays else None


def pack_grid(grid: Grid) -> dict[str, Any]:
    packed = {"support": grid.support, **pack_names(grid.names)}
    if grid.shape is not None:
        return packed | {"bounds": grid.bounds, "shape": grid.shape}
    if grid.weights is not None:
        packed["weights"] = grid.weights
    return packed | {"points": grid.points}


def unpack_grid(arrays: dict[str, Any], m: int) -> Grid:
    # m: the number of grid points in the file's mask or p-values
    options = {"names": unpack_names(arrays), "support": arrays["support"]}
    if "shape" in arrays:
        shape = arrays["shape"]
        # before the points are built, whose number a few bytes could set
        if math.prod(shape.tolist()) != m:
            raise ValueError(f"a grid of shape {shape.tolist()} does not have {m} points")
        return Grid.regular(arrays["bounds"], shape, **options)
    weights = arrays.get("weights")
    grid = Grid(arrays["points"], weights=weights, **options)
    if weights is not None:
        if not np.isclose(weights.sum(), 1):
            raise ValueError("the weights do not sum to one")
        # as saved: normalizing them again changes their last digits
        grid._weights = read_only(as_float64("weights", weights))
    return grid
