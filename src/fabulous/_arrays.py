import importlib
import sys
import warnings
from collections.abc import Iterable, Iterator, Sequence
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

# levels closer than this are one level. It is the unit of `miscoverage`'s rounding, so such
# levels have one α up to that rounding; arithmetic on levels errs by a few 1e-16, and
# telling two levels this close apart would take more than 1e12 pairs
LEVEL_TOLERANCE = 1e-12


def from_package(value: object, package: str) -> bool:
    # detects an object of a package not imported yet without importing it (PyTorch is
    # imported on first use, DECISIONS #61); through the MRO, so that subclasses from
    # other packages (sbi's priors are torch's) are included
    return any(cls.__module__.split(".")[0] == package for cls in type(value).__mro__)


def import_extra(module: str, name: str | None = None, package: str | None = None) -> Any:
    # name: what the message calls the module; package: what pip installs
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(
            f"this needs {name or module}; install it with pip install '{package or module}'"
        ) from error


def as_float64(name: str, value: Any, *, copy: bool = True) -> FloatArray:
    if from_package(value, "torch"):
        value = value.detach().cpu().numpy()
    try:
        array = np.asarray(value)
        if array.dtype.kind != "c":
            # NumPy would drop the imaginary part
            return np.array(value, dtype=np.float64) if copy else np.asarray(value, np.float64)
    except (TypeError, ValueError) as error:
        # SciPy's sparse arrays, whose error in NumPy does not name the cause
        sparse = "sparse input is not supported, so pass its toarray()"
        reason = sparse if hasattr(value, "toarray") else error
        raise TypeError(
            f"{name} must be an array of numbers, got {type(value).__name__} ({reason})"
        ) from error
    raise ValueError(f"Complex data not supported: {name} is complex; pass real numbers")


def column_names(value: Any) -> tuple[str, ...] | None:
    # the names of a data frame's columns when they are strings, as scikit-learn reads them
    names = tuple(getattr(value, "columns", ()))
    return names if names and all(isinstance(name, str) for name in names) else None


def symbols(symbol: str, n: int) -> tuple[str, ...]:
    # what a text calls n parameters without names: θ, or θ1, θ2, …
    return (symbol,) if n == 1 else tuple(f"{symbol}{j + 1}" for j in range(n))


def counted(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def as_columns(name: str, value: Any, p: int, names: Sequence[str] | None) -> tuple[int, ...]:
    # distinct ones of p parameters, given by index or, where they have names, by name; a
    # single one needs no list
    if getattr(value, "ndim", None) == 0:
        value = value.item()
    one = isinstance(value, str) or not isinstance(value, Iterable)
    names = names or ()
    columns = [
        names.index(each) if isinstance(each, str) and each in names else each
        for each in ([value] if one else value)
    ]
    # True and False are the integers 1 and 0 to Python, and a mask to NumPy
    whole = all(
        isinstance(j, int | np.integer) and not isinstance(j, bool) and 0 <= j < p for j in columns
    )
    if not columns or not whole or len(set(columns)) < len(columns):
        named = f", or by name, {', '.join(names)}" if names else ""
        raise ValueError(
            f"{name} must hold distinct parameters by index, 0 to {p - 1}{named}; got {value!r}"
        )
    return tuple(int(j) for j in columns)


def as_parameters(name: str, value: Any, *, dim: int | None = None) -> FloatArray:
    if value is None:
        # NumPy would convert it to one NaN
        raise TypeError(f"{name} must be parameter values, shape (n, p), got None")
    array = as_float64(name, value)
    shape = array.shape
    if array.ndim < 2:
        array = array.reshape(-1, 1)
    if array.ndim == 2 and array.shape[1] == 0:
        # in scikit-learn's words, by which its estimator checks know it
        got = f"0 feature(s) (shape={shape}) while a minimum of 1 is required"
        raise ValueError(f"{name} must have shape (n, p), got {got}, for p")
    if array.ndim != 2 or 0 in shape:
        raise ValueError(f"{name} must have shape (n, p) with n, p >= 1, got {shape}")
    if dim is not None and array.shape[1] != dim:
        raise ValueError(f"{name} must have shape (n, {dim}), got shape {shape}")
    bad = ~np.isfinite(array).all(axis=1)
    if bad.any():
        rows = np.flatnonzero(bad)[:10].tolist()
        raise ValueError(f"{name} must be finite; rows {rows} hold NaN or infinity; leave them out")
    return array


def as_levels(name: str, value: Any) -> FloatArray:
    # confidence levels 1 − α: a number, shape (), or a sequence, shape (k,)
    if from_package(value, "fabulous"):
        raise TypeError(
            f"{name} must be a number or a sequence of numbers, got {type(value).__name__}; "
            "pass a grid by name, as grid=, to a function that takes one"
        )
    levels = np.asarray(value)
    if levels.dtype in (np.float16, np.float32):
        # the decimal it was typed as: 0.9 in float32 is 0.89999998 in float64
        levels = levels.astype(str)
    levels = levels.astype(np.float64)
    if levels.ndim > 1 or levels.size == 0:
        raise ValueError(
            f"{name} must be a number or a sequence of numbers, got shape {levels.shape}"
        )
    # a level nearer to 0 or 1 than the tolerance has α = 1 or 0 after rounding
    inside = (levels > LEVEL_TOLERANCE) & (levels < 1 - LEVEL_TOLERANCE)
    if not inside.all():
        raise ValueError(
            f"{name} must be a number or a sequence of numbers in (0, 1), such as 0.95 for "
            f"95%, and farther than {LEVEL_TOLERANCE:g} from 0 and 1, got {value!r}"
        )
    return levels


def as_observations(name: str, value: Any) -> Any:
    # a tensor is kept as it is, for a PyTorch model on its own device (spec §4); an array
    # is not copied, since callers only read it
    array = value if from_package(value, "torch") else as_float64(name, value, copy=False)
    if array.ndim == 0 or array.shape[0] == 0:
        raise ValueError(
            f"{name} must have shape (n, *event_shape) with n >= 1, got {tuple(array.shape)}; "
            "one observation keeps an axis of length 1 in front"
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
            f"theta and x must have the same number of rows, got {len(theta)} and {len(x)}; "
            "pass one observation for each parameter value"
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


class ReadOnlyArrays:
    # keeps the arrays of an immutable object read-only through pickle and copy.deepcopy,
    # which restore every array as writable
    __slots__ = ()

    def __setstate__(self, state: Any) -> None:
        # the state of an object with __slots__ is a pair of the dictionary of a subclass
        # without them, or None, and the slots
        for attributes in state if isinstance(state, tuple) else (state,):
            for name, value in (attributes or {}).items():
                setattr(self, name, read_only(value) if isinstance(value, np.ndarray) else value)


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
