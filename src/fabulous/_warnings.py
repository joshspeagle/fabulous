import contextlib
import sys
import warnings
from collections.abc import Iterator
from contextvars import ContextVar
from types import FrameType

from fabulous.warnings import FabulousWarning

# `warnings.catch_warnings` changes the filters of the whole process, so that two threads which
# leave it in another order than they entered keep the filters of one of them. A context variable
# has a value of its own in each thread
_SILENCED: ContextVar[tuple[type[FabulousWarning], ...]] = ContextVar("silenced", default=())
# the warnings given since the start of `each_once`, None outside it
_GIVEN: ContextVar[set[tuple[type[FabulousWarning], str]] | None] = ContextVar(
    "given", default=None
)


def warn(message: str, category: type[FabulousWarning]) -> None:
    # every warning of the package, from the user's line
    if issubclass(category, _SILENCED.get()):
        return
    given = _GIVEN.get()
    if given is not None:
        if (category, message) in given:
            return
        given.add((category, message))
    warnings.warn(message, category, stacklevel=_user_stacklevel())


@contextlib.contextmanager
def silenced(category: type[FabulousWarning]) -> Iterator[None]:
    # without the package's warnings of a category. Those that a user's statistic or a library
    # raises are not affected
    token = _SILENCED.set((*_SILENCED.get(), category))
    try:
        yield
    finally:
        _SILENCED.reset(token)


@contextlib.contextmanager
def each_once() -> Iterator[None]:
    # with each of the package's warnings at most once
    token = _GIVEN.set(set())
    try:
        yield
    finally:
        _GIVEN.reset(token)


def _user_stacklevel() -> int:
    # the stacklevel that names the first frame outside fabulous, for warnings.warn called
    # in the caller of this function: the user's line, however deep the call chain
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and frame.f_globals.get("__name__", "").split(".")[0] == "fabulous":
        frame, level = frame.f_back, level + 1
    return level
