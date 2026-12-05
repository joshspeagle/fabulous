from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def is_torch(value: object) -> bool:
    # detects a PyTorch object without importing torch, which is an optional extra
    return type(value).__module__.startswith("torch")


def as_parameters(name: str, value: Any, *, dim: int | None = None) -> FloatArray:
    if is_torch(value):
        value = value.detach().cpu().numpy()
    try:
        array = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        kind = type(value).__name__
        raise TypeError(f"{name} must be an array of numbers, got {kind}") from error
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1 and dim in (None, 1):
        array = array.reshape(-1, 1)
    if array.ndim != 2 or 0 in array.shape or (dim is not None and array.shape[1] != dim):
        expected = "(n, p)" if dim is None else f"(n, {dim})"
        raise ValueError(f"{name} must have shape {expected} with n, p >= 1, got {array.shape}")
    bad = ~np.isfinite(array).all(axis=1)
    if bad.any():
        raise ValueError(f"{name} must be finite; rows {np.flatnonzero(bad)[:10].tolist()} are not")
    return array


def as_observations(name: str, value: Any) -> Any:
    if is_torch(value):
        array = value
    else:
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"{name} must be an array of numbers or a tensor, got {type(value).__name__}"
            ) from error
    if array.ndim == 0 or array.shape[0] == 0:
        raise ValueError(
            f"{name} must have shape (n, *event_shape) with n >= 1; "
            f"keep the leading axis for a single observation, got shape {tuple(array.shape)}"
        )
    return array


def positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be a positive integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


def read_only(array: FloatArray) -> FloatArray:
    array.setflags(write=False)
    return array


def as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None or (isinstance(rng, int | np.integer) and not isinstance(rng, bool)):
        return np.random.default_rng(rng)
    raise TypeError(
        f"rng must be a numpy.random.Generator, an integer seed or None, got {type(rng).__name__}"
    )


@contextmanager
def torch_seeded(rng: np.random.Generator) -> Iterator[None]:
    # torch.distributions and sbi's samplers take no torch.Generator, so PyTorch's global
    # state is forked and seeded from rng; the user's PyTorch state is restored on exit
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "this needs PyTorch; install it with pip install 'fabulous-sbi[torch]'"
        ) from error
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(rng.integers(2**63 - 1)))
        yield
