from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _is_tensor(value: object) -> bool:
    # detects a PyTorch tensor without importing torch, which is an optional extra
    return type(value).__module__.startswith("torch") and hasattr(value, "detach")


def _float64(name: str, value: Any) -> FloatArray:
    if _is_tensor(value):
        value = value.detach().cpu().numpy()
    try:
        return np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        kind = type(value).__name__
        raise TypeError(f"{name} must be an array of numbers, got {kind}") from error


def as_parameters(name: str, value: Any, *, dim: int | None = None) -> FloatArray:
    array = _float64(name, value)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1 and dim in (None, 1):
        array = array.reshape(-1, 1)
    expected = "(n, p)" if dim is None else f"(n, {dim})"
    if array.ndim != 2 or (dim is not None and array.shape[1] != dim):
        raise ValueError(f"{name} must have shape {expected}, got shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape {expected} with n, p >= 1, got {array.shape}")
    if not np.isfinite(array).all():
        rows = np.flatnonzero(~np.isfinite(array).all(axis=1))
        raise ValueError(f"{name} must be finite; rows {rows[:10].tolist()} are not")
    return array


def as_observations(name: str, value: Any) -> Any:
    if _is_tensor(value):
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


def chunks(n: int, batch_size: int) -> Iterator[slice]:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int | np.integer):
        raise TypeError(f"batch_size must be a positive integer, got {batch_size!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size}")
    for start in range(0, n, batch_size):
        yield slice(start, min(start + batch_size, n))


def as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None or (isinstance(rng, int | np.integer) and not isinstance(rng, bool)):
        return np.random.default_rng(rng)
    raise TypeError(
        f"rng must be a numpy.random.Generator, an integer seed or None, got {type(rng).__name__}"
    )


def torch_generator(rng: np.random.Generator, *, device: Any = "cpu") -> Any:
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "this needs PyTorch; install it with pip install 'fabulous-sbi[torch]'"
        ) from error
    generator = torch.Generator(device=device)
    generator.manual_seed(int(rng.integers(2**63 - 1)))
    return generator
