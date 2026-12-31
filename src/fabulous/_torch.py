import contextlib
import copy
import functools
import math
import sys
import threading
import types
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np

from fabulous._arrays import ArrayT

# held by what uses state that PyTorch or sbi share between threads; reentrant, since a
# model called inside may use fabulous
TORCH_LOCK = threading.RLock()

# the number of running evaluations that hold each module in evaluation mode, by its id
_EVALUATIONS: Counter[int] = Counter()
_EVALUATIONS_LOCK = threading.Lock()

# what the search for modules leaves out, so that it stays small: the objects of these
# packages, the code of these, and the values that hold nothing
_CLOSED = sys.stdlib_module_names | {"torch", "numpy", "scipy", "sklearn", "matplotlib"}
_CLOSED_CODE = _CLOSED | {"fabulous", "sbi"}
_ATOMS = frozenset({types.NoneType, bool, int, float, str, np.ndarray, np.float64})


def torch_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(2**63 - 1))


def torch_ready(array: ArrayT) -> ArrayT:
    # PyTorch warns on a read-only array and refuses negative strides; np.require does not
    # remove one from an axis of length 1, which counts as contiguous
    if array.flags.writeable and min(array.strides, default=0) >= 0:
        return array
    return array.copy()


@contextlib.contextmanager
def torch_seeded(rng: np.random.Generator) -> Iterator[None]:
    # torch.distributions and sbi's samplers take no torch.Generator, so PyTorch's global
    # state is forked and seeded from rng; manual_seed seeds every CUDA device as well, so
    # all of them are forked, and the user's state is restored on exit. The lock keeps the
    # package's own threads apart (DECISIONS #195)
    import torch

    with TORCH_LOCK, torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        torch.manual_seed(torch_seed(rng))
        yield


@contextlib.contextmanager
def evaluation_mode(*models: Any) -> Iterator[None]:
    # The modules that the models hold or their functions refer to are in evaluation mode
    # inside, and each has its own mode again on exit. Threads that share a module are
    # counted, so that the last evaluation to finish restores it (DECISIONS #195)
    if sys.modules.get("torch") is None:
        yield
        return
    import torch

    modules = [part for part in _reachable(models, _held) if isinstance(part, torch.nn.Module)]
    with _EVALUATIONS_LOCK:
        held = [part for part in modules if _training(part) or _EVALUATIONS[id(part)]]
        _EVALUATIONS.update(map(id, held))
        for part in held:
            part.training = False
    try:
        yield
    finally:
        with _EVALUATIONS_LOCK:
            _EVALUATIONS.subtract(map(id, held))
            restored = [part for part in held if not _EVALUATIONS[id(part)]]
            for part in restored:
                del _EVALUATIONS[id(part)]
                part.training = True


def _training(module: Any) -> bool:
    # a frozen TorchScript module has no attribute training
    return bool(getattr(module, "training", False))


def _reachable(value: Any, held: Callable[[Any], Iterable[Any]]) -> Iterable[Any]:
    # value and what it holds, each once; keeping the parts keeps their ids unique
    found: dict[int, Any] = {}
    waiting = [value]
    while waiting:
        part = waiting.pop()
        if id(part) not in found:
            found[id(part)] = part
            waiting.extend([item for item in held(part) if type(item) not in _ATOMS])
    return found.values()


def _held(value: Any) -> list[Any]:
    # what a value holds or, for a function, refers to
    import torch

    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, list | tuple):
        return list(value)
    if isinstance(value, functools.partial):
        return [value.func, value.args, value.keywords]
    if isinstance(value, types.MethodType):
        return [value.__self__, value.__func__]
    if isinstance(value, classmethod | staticmethod):
        return [value.__func__]
    if isinstance(value, property):
        return [value.fget]
    if isinstance(value, types.FunctionType):
        return _referred(value)
    if isinstance(value, type):
        return [dict(vars(cls)) for cls in value.__mro__ if _package(cls) not in _CLOSED_CODE]
    if isinstance(value, torch.nn.Module):
        return [*value.children(), vars(value), type(value)]
    distributions = torch.distributions.Distribution | torch.distributions.Transform
    known = isinstance(value, distributions | types.SimpleNamespace)
    if known or _package(type(value)) not in _CLOSED:
        return [getattr(value, "__dict__", None), type(value)]
    return []


def _package(value: Any) -> str:
    return str(value.__module__).partition(".")[0]


def _referred(function: types.FunctionType) -> list[Any]:
    # the closure of a function, its defaults, and the globals that it or a function defined
    # in it names
    held: list[Any] = [function.__defaults__, function.__kwdefaults__]
    for cell in function.__closure__ or ():
        with contextlib.suppress(ValueError):  # the cell of a name not assigned yet
            held.append(cell.cell_contents)
    codes = [function.__code__] if _package(function) not in _CLOSED_CODE else []
    while codes:
        code = codes.pop()
        codes += [part for part in code.co_consts if isinstance(part, types.CodeType)]
        held += [function.__globals__.get(name) for name in code.co_names]
    return held


def _parts(distribution: Any) -> Iterable[Any]:
    # a PyTorch distribution, the distributions and transforms it is built of, and the
    # tensors that they hold, without the last pair of points that a transform caches
    import torch

    kinds = (torch.distributions.Distribution, torch.distributions.Transform)

    def held(part: Any) -> Iterable[Any]:
        if isinstance(part, list | tuple):
            return part
        if isinstance(part, kinds):
            return [value for name, value in vars(part).items() if name != "_cached_x_y"]
        return ()

    return _reachable(distribution, held)


def distribution_device(distribution: Any) -> Any:
    # the device of a PyTorch distribution's parameters, None without tensors
    import torch

    tensors = (part for part in _parts(distribution) if isinstance(part, torch.Tensor))
    return next((tensor.device for tensor in tensors), None)


def log_density(distribution: Any, value: Any) -> Any:
    # The log density of a PyTorch distribution, −inf outside its support, where PyTorch
    # raises or may return NaN or a finite number (DECISIONS #195, c and d)
    import torch

    if not isinstance(distribution, torch.distributions.Distribution):
        return distribution.log_prob(value)
    if not _fits(distribution, value):
        # PyTorch would broadcast one column of θ over several parameters
        raise ValueError(
            "the last axis of theta must match event_shape of the distribution, "
            f"{tuple(distribution.event_shape)}, got shape {tuple(value.shape)}"
        )
    if any(isinstance(part, torch.Tensor) and part.isnan().any() for part in _parts(distribution)):
        return distribution.log_prob(value)
    return _extended(distribution).log_prob(value)


def _fits(distribution: Any, value: Any) -> bool:
    # whether the last axes of value are the event's
    event = tuple(distribution.event_shape)
    return value.ndim >= len(event) and tuple(value.shape[value.ndim - len(event) :]) == event


def _extended(value: Any) -> Any:
    # A copy of a distribution, and of the distributions and transforms it is built of, whose
    # log density is −inf outside the support (DECISIONS #195, c and d)
    from torch import distributions

    if type(value) in (list, tuple):
        return type(value)(_extended(part) for part in value)
    if not isinstance(value, distributions.Distribution | distributions.Transform):
        return value
    if isinstance(value, distributions.transforms._InverseTransform):
        return _extended(value.inv).inv
    extended: Any = copy.copy(value)  # a transform without its inverse, _inv
    vars(extended).update(
        {name: _extended(part) for name, part in vars(value).items() if name != "_inv"}
    )
    if isinstance(value, distributions.Transform):
        return extended
    try:
        support = value.support
    except NotImplementedError:
        return extended
    constraints: Any = distributions.constraints
    if support is None or constraints.is_dependent(support):
        return extended
    extended._validate_args = False
    # a mixture's components give its support, not the intersection that PyTorch declares
    mixture = any(isinstance(part, distributions.MixtureSameFamily) for part in _parts(value))
    if isinstance(value, distributions.TransformedDistribution) or not mixture:
        extended.log_prob = functools.partial(_masked, extended.log_prob, support)
    return extended


def _masked(log_prob: Callable[[Any], Any], support: Any, value: Any) -> Any:
    # NaN at a NaN value, which an inverse transform can give (DECISIONS #195, d)
    import torch

    values = log_prob(value)
    for mask, fill in ((~support.check(value), -math.inf), (value.isnan(), math.nan)):
        if mask.ndim > values.ndim:  # a mask of each coordinate of an event
            mask = mask.flatten(values.ndim).any(-1)
        values = torch.where(mask, fill, values)
    return values
