import html
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from fabulous._arrays import import_extra, symbols
from fabulous.grid import Grid

# the rows of a table in a notebook, which stays small whatever the size of the result
ROWS = 10

# the name and the values of a table's column
Column = tuple[str, Any]


def parameter_names(grid: Grid) -> tuple[str, ...]:
    return grid.names or symbols("θ", grid.dim)


def _check_distinct(names: Sequence[str]) -> None:
    clash = sorted({name for name in names if names.count(name) > 1})
    if clash:
        raise ValueError(
            f"the parameter names {clash} are also names of the table's other columns or "
            "dimensions; give the grid other names for all the parameters, fab.Grid(…, names=…), "
            "or without a grid the columns of θ at fit"
        )


def data_frame(columns: Sequence[Column], *, copy: bool = True) -> Any:
    # without a copy, the arrays belong to the frame, which can change them
    _check_distinct([name for name, _ in columns])
    pandas = import_extra("pandas")
    return pandas.DataFrame(dict(columns), copy=copy)


def data_array(name: str, values: Any, leading: dict[str, Any], grid: Grid) -> Any:
    # values of shape (*leading, m): a regular grid's m points are one dimension for each
    # parameter, and any other grid's are the dimension "point"
    parameters = parameter_names(grid)
    coordinates: dict[str, Any] = dict(leading)
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    if grid.shape is None:
        _check_distinct([*leading, "point", *parameters])
        dims, shape = ("point",), (len(grid),)
        for k, parameter in enumerate(parameters):
            coordinates[parameter] = ("point", grid.points[:, k])
    else:
        _check_distinct([*leading, *parameters])
        dims, shape = parameters, grid.shape
        for k, parameter in enumerate(parameters):
            # the last axis varies fastest
            step = math.prod(shape[k + 1 :])
            coordinates[parameter] = grid.points[::step, k][: shape[k]]
    xarray = import_extra("xarray")
    return xarray.DataArray(
        values.reshape(*values.shape[:-1], *shape),
        dims=(*leading, *dims),
        coords=coordinates,
        name=name,
    )


def html_table(caption: str, columns: Sequence[Column], total: int) -> str:
    # total: the rows of the whole table, of which the columns can hold the first ones. Names
    # can hold any text, from a file too, so every text is escaped
    if total > ROWS:
        caption += f", first {ROWS} of {total} rows"
    head = "".join(f"<th>{html.escape(name)}</th>" for name, _ in columns)
    rows = zip(*(values[:ROWS] for _, values in columns), strict=True)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(_text(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return (
        f"<table><caption>{html.escape(caption)}</caption>"
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


def _text(value: Any) -> str:
    return value if isinstance(value, str) else f"{value:.6g}"


def missing_text(sampled: bool) -> str:
    # what tables and plots write for a set without points: a search cannot show it is empty
    return "not found" if sampled else "empty"


def interval_text(interval: Any, sampled: bool) -> str:
    lower, upper = interval
    return missing_text(sampled) if np.isnan(lower) else f"[{lower:.6g}, {upper:.6g}]"
