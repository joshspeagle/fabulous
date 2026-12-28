import importlib
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from fabulous.warnings import DataReuseWarning

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
ArrayT = TypeVar("ArrayT", bound=np.ndarray)

# pairs of a statistic and a parameter evaluated at once: a calibrator's temporary arrays
# then hold a few MB, whatever the size of the result, and those of the bisection for
# "pvalue" critical values about 50 MB in PyTorch
BLOCK_ENTRIES = 2**16


def from_package(value: object, package: str) -> bool:
    # detects an object of a package not imported yet without importing it (PyTorch is
    # imported on first use, DECISIONS #61); through the MRO, so that subclasses from
    # other packages (sbi's priors are torch's) are included
    return any(cls.__module__.split(".")[0] == package for cls in type(value).__mro__)


def import_extra(module: str, name: str, extra: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(
            f"this needs {name}; install it with pip install 'fabulous-sbi[{extra}]'"
        ) from error


def as_float64(name: str, value: Any, *, copy: bool = True) -> FloatArray:
    if from_package(value, "torch"):
        value = value.detach().cpu().numpy()
    try:
        if copy:
            return np.array(value, dtype=np.float64)
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        kind = type(value).__name__
        raise TypeError(f"{name} must be an array of numbers, got {kind}") from error


def as_parameters(name: str, value: Any, *, dim: int | None = None) -> FloatArray:
    array = as_float64(name, value)
    if array.ndim < 2:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(f"{name} must have shape (n, p) with n, p >= 1, got {array.shape}")
    if dim is not None and array.shape[1] != dim:
        raise ValueError(f"{name} must have shape (n, {dim}), got shape {array.shape}")
    bad = ~np.isfinite(array).all(axis=1)
    if bad.any():
        raise ValueError(f"{name} must be finite; rows {np.flatnonzero(bad)[:10].tolist()} are not")
    return array


def as_levels(name: str, value: Any) -> FloatArray:
    # confidence levels 1 − α: a number, shape (), or a sequence, shape (k,)
    levels = np.asarray(value, dtype=np.float64)
    if levels.ndim > 1 or levels.size == 0 or not ((levels > 0) & (levels < 1)).all():
        raise ValueError(
            f"{name} must be a number or a sequence of numbers in (0, 1), got {value!r}"
        )
    return levels


def as_observations(name: str, value: Any) -> Any:
    # a tensor is kept as it is, for a PyTorch model on its own device (spec §4); an array
    # is not copied, since callers only read it
    array = value if from_package(value, "torch") else as_float64(name, value, copy=False)
    if array.ndim == 0 or array.shape[0] == 0:
        raise ValueError(
            f"{name} must have shape (n, *event_shape) with n >= 1, got {tuple(array.shape)}"
        )
    return array


def take(x: Any, index: npt.NDArray[np.intp]) -> Any:
    # rows of an array or a tensor; a tensor is indexed on its own device
    if from_package(x, "torch"):
        import torch

        return x[torch.as_tensor(index, device=x.device)]
    return x[index]


def miscoverage(level: Any) -> Any:
    # α = 1 − level, rounded to 12 decimals: the subtraction's representation error
    # (1 − 0.9 < 0.1) would otherwise make counts such as 20/α at 0.9 round up to 201,
    # and accept a p-value equal to α
    return np.round(1 - np.asarray(level, dtype=np.float64), 12)


def squared_norm(array: FloatArray) -> FloatArray:
    return np.asarray(np.einsum("...j,...j->...", array, array), np.float64)


def check_paired(theta: FloatArray, x: Any) -> None:
    if len(theta) != len(x):
        raise ValueError(
            f"theta and x must have the same number of rows, got {len(theta)} and {len(x)}"
        )


def positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be a positive integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


def user_stacklevel() -> int:
    # the stacklevel that names the first frame outside fabulous, for warnings.warn called
    # in the caller of this function: the user's line, however deep the call chain
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and frame.f_globals.get("__name__", "").split(".")[0] == "fabulous":
        frame, level = frame.f_back, level + 1
    return level


def warn_reuse(shared: int, n: int) -> None:
    # the diagnostics' data-reuse check (spec §11.3), shared by the calibrator and fab.coverage
    if shared:
        warnings.warn(
            f"{shared} of {n} diagnostic parameter values are among the calibration "
            "parameters, so the diagnostics are optimistic there; diagnose on pairs "
            "simulated apart from the calibration set",
            DataReuseWarning,
            stacklevel=user_stacklevel(),
        )


def blocks(n: int, width: int) -> Iterator[slice]:
    # slices of n rows, each of `width` pairs, that hold BLOCK_ENTRIES pairs, or one row
    step = max(1, BLOCK_ENTRIES // max(1, width))
    return (slice(start, start + step) for start in range(0, n, step))


def with_nuisance(theta: FloatArray, nuisance: FloatArray) -> FloatArray:
    # each θ (N, p) paired with every nuisance point (g, q), θ-major: (N · g, p + q)
    g = len(nuisance)
    return np.hstack([np.repeat(theta, g, axis=0), np.tile(nuisance, (len(theta), 1))])


def row_keys(array: FloatArray) -> npt.NDArray[np.void]:
    # each row of float64 as one opaque item, equal exactly when the rows are (−0.0 as
    # 0.0), for np.isin and np.unique over rows
    rows = np.ascontiguousarray(array + 0.0, np.float64)
    return rows.view(np.dtype((np.void, rows.itemsize * rows.shape[1])))[:, 0]


def distinct_rows(theta: FloatArray) -> tuple[FloatArray, npt.NDArray[np.intp]]:
    # the distinct rows of θ, and the index of each row among them
    _, first, inverse = np.unique(row_keys(theta), return_index=True, return_inverse=True)
    return theta[first], inverse


def read_only(array: ArrayT) -> ArrayT:
    array.setflags(write=False)
    return array


def as_rng(name: str, rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, int | np.integer) and not isinstance(rng, bool):
        if rng < 0:
            raise ValueError(f"{name} must be a nonnegative integer seed, got {rng}")
        return np.random.default_rng(rng)
    raise TypeError(
        f"{name} must be a numpy.random.Generator, an integer seed or None, got "
        f"{type(rng).__name__}"
    )


@contextmanager
def torch_seeded(rng: np.random.Generator) -> Iterator[None]:
    # torch.distributions and sbi's samplers take no torch.Generator, so PyTorch's global
    # state is forked and seeded from rng; manual_seed seeds every CUDA device as well, so
    # all of them are forked, and the user's state is restored on exit
    import torch

    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        torch.manual_seed(int(rng.integers(2**63 - 1)))
        yield
