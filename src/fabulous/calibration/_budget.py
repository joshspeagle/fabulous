import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from fabulous._arrays import FloatArray, miscoverage, user_stacklevel
from fabulous.calibration._base import Method
from fabulous.warnings import CalibrationWarning

# the budget warning fires below 20 calibration points beyond the cutoff per neighborhood
# (spec §7.7, S9), at α = 0.05 when no level is given
_BEYOND_CUTOFF = 20
DEFAULT_LEVEL = 0.95
# The extrapolation warning (spec §7.1, DECISIONS #23): where the calibration θ are
# locally uniform, a point's distance D to the nearest of them has P(D > d) =
# exp(−c dᵖ), the same law for a calibration point and for any other point (Slivnyak's
# theorem), so 1% of points inside the proposal lie beyond the 99th percentile d₉₉ of
# the calibration set's own distances. The threshold d₉₉ · (ln 10⁹ / ln 100)^(1/p) is
# exceeded there with probability 10⁻⁹, and a hole of a few spacings still exceeds it.
# At a vertex of a box-shaped proposal only 2⁻ᵖ of a ball around θ lies inside it, so
# the threshold doubles to keep 10⁻⁹ there. Distances are taken between distinct θ, so
# that several pairs simulated at one θ do not make d₉₉ zero.
_EXTRAPOLATION_QUANTILE = 0.99
_FALSE_ALARM = 1e-9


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
            "parameter values and levels, so every value of the statistic is accepted "
            "there; a larger calibration set, or a lower level, gives a finite one",
            CalibrationWarning,
            stacklevel=user_stacklevel(),
        )


@dataclass(frozen=True, eq=False)
class Extrapolation:
    # the calibration parameters' nearest-neighbor search, and the distance beyond which
    # a point extrapolates from them
    scaler: StandardScaler
    neighbors: NearestNeighbors
    reach: float

    @classmethod
    def from_parameters(cls, theta: FloatArray) -> "Extrapolation":
        scaler = StandardScaler().fit(theta)
        distinct = np.unique(scaler.transform(theta), axis=0)
        if len(distinct) < 2:
            raise ValueError(
                f"theta must hold at least two distinct parameter values, got {len(distinct)}"
            )
        neighbors = NearestNeighbors(n_neighbors=1).fit(distinct)
        # kneighbors without points leaves each calibration point out of its own neighbors
        distances = neighbors.kneighbors()[0][:, 0]
        dim = theta.shape[1]
        stretch = 2 * (np.log(_FALSE_ALARM) / np.log(1 - _EXTRAPOLATION_QUANTILE)) ** (1 / dim)
        reach = float(np.quantile(distances, _EXTRAPOLATION_QUANTILE) * stretch)
        return cls(scaler, neighbors, reach)

    def warn(self, points: FloatArray, g: int) -> None:
        # points (N · g, p + q), θ-major: a value of θ extrapolates when any of its g
        # pairs with the nuisance grid does
        distances = self.neighbors.kneighbors(self.scaler.transform(points))[0][:, 0]
        far = (distances > self.reach).reshape(-1, g).any(axis=1)
        if far.any():
            warnings.warn(
                f"{far.sum()} of {len(far)} parameter values lie in a gap of the "
                "calibration parameters or outside them, so the calibration extrapolates "
                "there; simulate calibration pairs that cover them",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
