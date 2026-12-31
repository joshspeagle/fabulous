import warnings

import numpy as np

from fabulous._arrays import FloatArray, miscoverage, user_stacklevel
from fabulous.calibration._base import Method
from fabulous.warnings import CalibrationWarning

# the budget warning fires below 20 calibration points beyond the cutoff per neighborhood
# (spec §7.7, S9), at α = 0.05 when no level is given
_BEYOND_CUTOFF = 20
DEFAULT_LEVEL = 0.95


def warn_budget(method: Method, levels: FloatArray | None, n: int, dim: int) -> None:
    # n · α / m < 20: fewer than 20 calibration points beyond the cutoff in each of
    # the m neighborhoods, where the local coverage error's standard deviation exceeds
    # about α/4.5 (spec §7.7, S9); checked at the smallest α
    m = method.neighborhoods(dim)
    level = DEFAULT_LEVEL if levels is None else float(levels.max())
    needed = int(np.ceil(_BEYOND_CUTOFF * m / miscoverage(level)))
    if n < needed:
        named = (
            f"{level:g}" if levels is not None else f"{level:g}, assumed as no levels were given,"
        )
        warnings.warn(
            f"{n} calibration pairs are few for level {named} with {m} "
            f"neighborhood{'s' if m > 1 else ''}: about {needed} would give 20 pairs "
            "beyond the cutoff in each, and the local coverage error grows as the "
            "number shrinks",
            CalibrationWarning,
            stacklevel=user_stacklevel(),
        )


def warn_infinite(values: FloatArray) -> None:
    infinite = np.isposinf(values)
    if infinite.any():
        warnings.warn(
            f"the critical value is infinite at {infinite.mean():.1%} of the "
            "parameter values and levels, so every finite value of the statistic is accepted "
            "there; that is exact where more than α of the statistics are infinite, as at θ "
            "outside the support that a posterior declares, and elsewhere a larger calibration "
            "set, calibration θ in the support alone, or a lower level, gives a finite one",
            CalibrationWarning,
            stacklevel=user_stacklevel(),
        )
