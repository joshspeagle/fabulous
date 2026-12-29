import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from fabulous._arrays import BoolArray, FloatArray, blocks, user_stacklevel, with_nuisance
from fabulous.warnings import CalibrationWarning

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
                f"theta must hold at least two distinct parameter values, got {len(distinct)} "
                f"in {len(theta)} sample(s); simulate pairs at more values"
            )
        neighbors = NearestNeighbors(n_neighbors=1).fit(distinct)
        # kneighbors without points leaves each calibration point out of its own neighbors
        distances = neighbors.kneighbors()[0][:, 0]
        dim = theta.shape[1]
        stretch = 2 * (np.log(_FALSE_ALARM) / np.log(1 - _EXTRAPOLATION_QUANTILE)) ** (1 / dim)
        reach = float(np.quantile(distances, _EXTRAPOLATION_QUANTILE) * stretch)
        return cls(scaler, neighbors, reach)

    def beyond(self, theta: FloatArray, nuisance: FloatArray) -> npt.NDArray[np.intp]:
        # how many of the pairs of each θ (N, p) with the nuisance grid (g, q) extrapolate
        far = np.empty(len(theta), dtype=np.intp)
        for rows in blocks(len(theta), len(nuisance)):
            points = self.scaler.transform(with_nuisance(theta[rows], nuisance))
            distances = self.neighbors.kneighbors(points)[0][:, 0]
            far[rows] = (distances > self.reach).reshape(-1, len(nuisance)).sum(axis=1)
        return far

    def warn(self, theta: FloatArray, nuisance: FloatArray) -> BoolArray:
        # warns where a pair of θ extrapolates, and returns whether every pair does
        far = self.beyond(theta, nuisance)
        if far.any():
            warnings.warn(
                f"{np.count_nonzero(far)} of {len(far)} parameter values lie in a gap of the "
                "calibration parameters or outside them, so the calibration extrapolates "
                "there; simulate calibration pairs that cover them",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
        return far == len(nuisance)
