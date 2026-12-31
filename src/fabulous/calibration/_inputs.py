import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from fabulous._arrays import (
    FloatArray,
    as_observations,
    as_parameters,
    column_names,
    from_package,
    positive_int,
    user_stacklevel,
)
from fabulous.grid import Grid, _frame_names
from fabulous.warnings import GridWarning


@dataclass(frozen=True)
class Inputs:
    # the form of the calibration pairs, which the inputs of inference must share: a
    # calibration holds for the law of the statistic of such pairs alone (spec §4)
    #
    # the number p of parameters of interest, the first columns of the calibration θ
    dim: int
    # the number of columns of the calibration θ, and their names if it had any
    columns: int
    names: tuple[str, ...] | None
    # the shape of one observation, None when only its statistic was given, and the names
    # of the columns of x if it had any
    event_shape: tuple[int, ...] | None = None
    x_names: tuple[str, ...] | None = None

    @property
    def interest(self) -> tuple[str, ...] | None:
        return None if self.names is None else self.names[: self.dim]

    def parameters(self, theta: Any, name: str = "theta") -> FloatArray:
        # as_parameters would refuse an array of more axes without the fix
        array = as_parameters(name, theta) if getattr(theta, "ndim", 0) <= 2 else None
        if array is None or array.shape[1] != self.dim:
            raise ValueError(self._wrong_columns(name, np.shape(theta)))
        _check_names(name, column_names(theta), self.interest)
        return array

    def interest_of(self, theta: Any) -> FloatArray:
        # the parameters of interest of pairs given with or without the nuisance columns that
        # the calibration's θ had
        if np.shape(theta)[1:] != (self.columns,):
            return self.parameters(theta)
        _check_names("theta", column_names(theta), self.names)
        return as_parameters("theta", theta)[:, : self.dim]

    def grid(self, value: Any) -> Grid:
        if not isinstance(value, Grid):
            points = self.parameters(value, "grid")
            if isinstance(value, tuple) and np.shape(value) == (2,) and value[0] < value[1]:
                warnings.warn(
                    f"the grid {value} is read as two parameter values; for the range between "
                    f"them pass fab.Grid.regular({value}, n), with n points, and for the two "
                    "values a list",
                    GridWarning,
                    stacklevel=user_stacklevel(),
                )
            return Grid(points, names=_frame_names(value))
        if value.dim != self.dim:
            raise ValueError(self._wrong_columns("grid", value.points.shape))
        check_labels("grid", value.names, self.interest)
        return value

    def check_points(self, theta: Any, d: int, theta_dim: int | None) -> tuple[str, ...] | None:
        # of the points θ or (θ, ν), of d columns, at which an exact diagnostic simulates; the
        # names of the calibration for them
        same = d == self.columns
        split = self.dim if same and theta_dim is None else theta_dim
        check_interest("the calibrator has", self.dim, d, split)
        expected = self.names if same else self.interest
        if isinstance(theta, Grid):
            check_labels("theta", theta.names, expected)
        else:
            _check_names("theta", column_names(theta), expected)
        return expected

    def observations(self, x: Any) -> Any:
        array = as_observations("x", x)
        shape, expected = tuple(array.shape), self.event_shape
        if expected is None:
            return array
        if shape[1:] != expected and {shape[1:], expected} != {(), (1,)}:
            raise ValueError(_wrong_event_shape(shape, expected))
        _check_names("x", column_names(x), self.x_names)
        # one number for each observation, as a column or not: the statistic gets the form
        # it was calibrated with, since the other broadcasts against θ
        return array if shape[1:] == expected else array.reshape(len(array), *expected)

    def _wrong_columns(self, name: str, shape: tuple[int, ...]) -> str:
        extra = self.columns - self.dim
        if extra and shape[1:] == (self.columns,):
            fix = f"leave out the last {extra}, the nuisance parameters"
        elif self.event_shape is not None and shape[1:] == self.event_shape:
            fix = f"it has the shape of the observations, so pass {name} before x"
        elif shape == (self.dim,):
            fix = f"pass one parameter value with shape (1, {self.dim})"
        else:
            named = "" if self.interest is None else f", {list(self.interest)}"
            fix = f"pass the parameters of interest of the calibration{named}"
        return (
            f"{name} must have shape (n, {self.dim}), one column for each parameter of "
            f"interest, got shape {tuple(shape)}; {fix}"
        )


def _check_names(
    name: str, names: tuple[str, ...] | None, expected: tuple[str, ...] | None
) -> None:
    # unnamed input passes without a warning, since a plain array or grid is common; points
    # (θ, ν) can have columns after those of the calibration
    if expected is not None and names is not None and names[: len(expected)] != expected:
        raise ValueError(
            f"{name} has the names {list(names)}, but the calibration has {list(expected)}; "
            "pass those, in that order"
        )


def check_labels(
    name: str,
    names: tuple[str, ...] | None,
    expected: tuple[str, ...] | None,
    among: tuple[str, ...] | None = None,
) -> None:
    # names of which the calibration has none (`among`, by default those expected) are labels
    # for a plot, such as "$\mu$"
    if names and expected and set(names) & set(among or expected):
        _check_names(name, names, expected)


def check_theta_dim(theta_dim: Any, d: int) -> int:
    p = positive_int("theta_dim", theta_dim)
    if p > d:
        raise ValueError(f"theta_dim must be at most {d}, the columns of theta, got {p}")
    return p


def check_interest(owner: str, dim: int, d: int, theta_dim: Any) -> None:
    # that points of d columns, split by theta_dim, have the owner's parameters of interest
    if d < dim:
        raise ValueError(
            f"theta must have shape (k, {dim}), one column for each parameter of interest, "
            f"got {d} columns"
        )
    p = d if theta_dim is None else check_theta_dim(theta_dim, d)
    if p != dim:
        raise ValueError(
            f"theta has {p} parameters of interest, but {owner} {dim}; when the later columns "
            f"of theta are nuisance parameters, pass theta_dim={dim}"
        )


def _wrong_event_shape(shape: tuple[int, ...], expected: tuple[int, ...]) -> str:
    if shape == expected:
        fix = f"pass one observation as x[None], with shape {(1, *shape)}"
    else:
        fix = (
            f"the calibration holds for observations of shape {expected} alone, since with "
            "another shape, for example another number of draws, the statistic has another law"
        )
    needed = f"(n, {', '.join(map(str, expected))})" if expected else "(n,)"
    return f"x must have shape {needed}, as in the calibration, got {shape}; {fix}"


def evaluate(
    call: Callable[..., FloatArray], parameters: Any, x: Any, batch_size: int | None, rng: Any
) -> FloatArray:
    # λ by Statistic.paired or Statistic.grid. A model that refuses NaN counts the pairs
    # it is given, so its error is raised with the numbers of the observations added
    if batch_size is not None:
        positive_int("batch_size", batch_size)
    try:
        return call(parameters, x, batch_size=batch_size, rng=rng)
    except ValueError as error:
        finite = x.isfinite().cpu().numpy() if from_package(x, "torch") else np.isfinite(x)
        rows = np.flatnonzero(~finite.all(axis=tuple(range(1, finite.ndim))))
        if rows.size:
            error.args = (f"{error}; x holds NaN or infinity in observations {rows[:10].tolist()}",)
        raise
