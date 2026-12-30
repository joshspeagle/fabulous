import contextlib
import warnings
from typing import Any, NamedTuple

import numpy as np

from fabulous._arrays import (
    LEVEL_TOLERANCE,
    FloatArray,
    as_levels,
    as_rng,
    from_package,
    read_only,
    user_stacklevel,
)
from fabulous.calibration._base import AtLevels, Method
from fabulous.calibration._budget import DEFAULT_LEVEL
from fabulous.calibration._conformal import Conformal, Partition, QuantileConformal
from fabulous.calibration._inputs import check_labels, check_theta_dim
from fabulous.calibration._pvalue import PValue
from fabulous.calibration._quantile import Quantile
from fabulous.grid import Grid, _as_grid
from fabulous.models import PosteriorModel, _hint
from fabulous.statistics import LogPosterior, Statistic
from fabulous.warnings import CalibrationWarning

METHODS: dict[str, type[Method]] = {
    kind.name: kind for kind in (Quantile, PValue, QuantileConformal, Conformal, Partition)
}


class Settings(NamedTuple):
    # a calibrator's parameters, checked and "auto" resolved
    statistic: Statistic | None
    method: Method
    levels: FloatArray | None
    nuisance: str
    nuisance_grid: Grid | None
    rng: np.random.Generator

    @property
    def uses_atoms(self) -> bool:
        # whether the cutoffs or p-values use the discrete statistic's values (§7.2)
        return isinstance(self.method, AtLevels | PValue) and self.method.discrete


def resolve(
    *,
    statistic: Any,
    method: Any,
    levels: Any,
    estimator: Any,
    nuisance: Any,
    nuisance_grid: Any,
    random_state: Any,
) -> Settings:
    name, levels = _resolve_method(method, levels)
    grid = _resolve_nuisance(nuisance, nuisance_grid, name)
    statistic = _resolve_statistic(statistic)
    # the estimator is checked here, before the statistic is evaluated; without levels, the
    # budget warning and partition's α_min use α = 0.05 (§7.7, S8)
    budget = levels if levels is not None else np.array([DEFAULT_LEVEL])
    unfitted = METHODS[name](budget, estimator)
    unfitted.discrete = statistic is not None and statistic.discrete
    rng = as_rng("random_state", random_state)
    return Settings(statistic, unfitted, levels, nuisance, grid, rng)


def _resolve_method(method: Any, levels: Any) -> tuple[str, FloatArray | None]:
    if method != "auto" and method not in METHODS:
        names = ", ".join(["auto", *METHODS])
        raise ValueError(f"method must be one of {names}, got {method!r}")
    if levels is not None:
        levels = np.unique(as_levels("levels", levels))
        # one of each group of levels that are equal up to the rounding of their arithmetic;
        # read-only, as the learner shares it
        levels = read_only(levels[np.diff(levels, prepend=0) > LEVEL_TOLERANCE])
        if levels[-1] < 0.5:
            warnings.warn(
                f"levels are confidence levels 1 − α, and at {levels.tolist()} most sets miss "
                f"θ; for α = {levels[-1]:g} pass levels={1 - levels[-1]:g}",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
    if method == "auto":
        method = "quantile" if levels is not None else "pvalue"
    if issubclass(METHODS[method], AtLevels) and levels is None:
        raise ValueError(f"method={method!r} needs levels, the confidence levels to fit")
    return method, levels


def _resolve_nuisance(nuisance: Any, grid: Any, method: str) -> Grid | None:
    if nuisance not in ("max", "average"):
        raise ValueError(f'nuisance must be "max" or "average", got {nuisance!r}')
    if nuisance == "average" and grid is not None:
        raise ValueError('nuisance_grid is for nuisance="max"; "average" takes no grid')
    if method == "marginal_conformal" and grid is not None:
        # its calibration does not depend on the parameters, so the maximum over ν
        # would return the marginal result at g times the cost
        raise ValueError(
            'nuisance_grid has no effect with method "marginal_conformal", whose cutoff '
            'is the same at every parameter; use "partition", "quantile" or "pvalue"'
        )
    return None if grid is None else _as_grid("nuisance_grid", grid)


def _resolve_statistic(statistic: Any) -> Statistic | None:
    if not isinstance(statistic, Statistic) and (
        isinstance(statistic, PosteriorModel) or from_package(statistic, "sbi")
    ):
        # an unconditional distribution or an sbi trainer gets the message below
        with contextlib.suppress(TypeError):
            statistic = LogPosterior(statistic)
    if statistic is not None and not isinstance(statistic, Statistic):
        raise TypeError(
            "statistic must be a fab.Statistic or a posterior with log_prob(theta, x), "
            f"got {type(statistic).__name__}; wrap a function fn(theta, x) as "
            "fab.Statistic(fn), and a conditional distribution as fab.LogPosterior(model)"
            + _hint(statistic, "posterior")
        )
    return statistic


def interest_dim(d: int, names: tuple[str, ...] | None, theta_dim: Any, settings: Settings) -> int:
    # the number p of parameters of interest among the d columns of θ, checked against the
    # nuisance strategy and, before the statistic is evaluated, against the names of the
    # nuisance grid and a "pvalue" classifier's constraint
    grid = settings.nuisance_grid
    p = _interest(d, theta_dim, settings.nuisance, grid)
    if grid is not None and names is not None:
        check_labels("nuisance_grid", grid.names, names[p:], among=names)
    if isinstance(settings.method, PValue):
        settings.method.check_columns(p + (0 if grid is None else grid.dim))
    return p


def _interest(d: int, theta_dim: Any, nuisance: str, grid: Grid | None) -> int:
    if theta_dim is None:
        # with a nuisance grid, its dimension q fixes p = d − q, so that a clone,
        # which keeps the grid, fits the same columns (#73)
        q = 0 if grid is None else grid.dim
        if d <= q:
            raise ValueError(
                f"theta has {d} columns, so it holds no parameter of interest beyond "
                f"the {q} nuisance parameters of nuisance_grid"
            )
        return d - q
    p = check_theta_dim(theta_dim, d)
    q = d - p
    if nuisance == "max" and q > 0 and grid is None:
        raise ValueError(
            f'nuisance="max" needs nuisance_grid, the values of the {q} nuisance '
            'parameters over which the maximum is taken; or use nuisance="average"'
        )
    if grid is not None and grid.dim != q:
        raise ValueError(
            f"nuisance_grid has dimension {grid.dim}, but theta has {q} "
            f"nuisance columns beyond theta_dim={p}"
        )
    return p


def requested_levels(level: Any, fitted: FloatArray | None) -> FloatArray:
    # the levels asked for, or without any the one level of the fit
    if level is not None:
        return as_levels("level", level)
    if fitted is None or len(fitted) != 1:
        at = "without levels" if fitted is None else f"at {fitted.tolist()}"
        raise ValueError(f"level is required for a calibrator fitted {at}")
    return np.array(fitted[0])


def check_levels(levels: FloatArray, fitted: FloatArray) -> FloatArray:
    # the fitted levels that the levels asked for equal within the tolerance
    distance = np.abs(levels[:, None] - fitted)
    missing = levels[distance.min(axis=1) > LEVEL_TOLERANCE]
    if missing.size:
        names = ", ".join(f"{value:g}" for value in fitted)
        raise ValueError(
            f"level {missing[0]:g} was not fitted; this calibrator has confidence levels {names}"
        )
    return fitted[distance.argmin(axis=1)]


def check_randomize(randomize: Any, method: str) -> None:
    if not isinstance(randomize, bool | np.bool_):
        raise TypeError(f"randomize must be True or False, got {randomize!r}")
    if randomize and method not in ("marginal_conformal", "partition"):
        # an estimated P̂(Λ > t) is not exact, and randomizing "pvalue" with the next
        # calibration atom lowered coverage on Counting (DECISIONS #26)
        raise TypeError(
            f'randomize is for method "marginal_conformal" or "partition", whose p-values count '
            f'the ties of the calibration statistics, not for "{method}"'
        )
