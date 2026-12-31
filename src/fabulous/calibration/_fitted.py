from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy import special

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    blocks,
    distinct_rows,
    from_package,
    read_only,
    row_keys,
    take,
    with_nuisance,
)
from fabulous.calibration._base import AtLevels, Method
from fabulous.calibration._budget import warn_budget, warn_infinite
from fabulous.calibration._discrete import Atoms
from fabulous.calibration._extrapolation import Extrapolation
from fabulous.calibration._inputs import Inputs
from fabulous.calibration._pvalue import PValue
from fabulous.calibration._settings import check_levels
from fabulous.results import _above
from fabulous.statistics import Statistic

# The largest probability of a data-reuse warning for independent θ in float32
# (DECISIONS #226)
_REUSE_ERROR = 1e-4


def _in_float32(theta: FloatArray) -> FloatArray:
    # θ rounded to float32, an infinity beyond its range
    with np.errstate(over="ignore"):
        return theta.astype(np.float32).astype(np.float64)


@dataclass(frozen=True, eq=False)
class Fitted:
    # all that inference uses of one fit. A refit makes another, so sets that hold this
    # one keep the calibration they were computed with
    method: Method
    statistic: Statistic | None
    # a discrete statistic's values, by which cutoffs and p-values are placed, else None
    atoms: Atoms | None
    inputs: Inputs
    n: int
    # the nuisance grid (g, q), one point of dimension 0 without nuisances
    nuisance_points: FloatArray
    extrapolation: Extrapolation
    # the calibration θ, by row, for the data-reuse check of the diagnostics (§11.3)
    theta_keys: npt.NDArray[np.void]

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        # ĉ_α(θ) at θ (N, p), (N, k), the maximum over the nuisance grid
        return self._cutoffs(theta, levels)[0]

    def _cutoffs(self, theta: FloatArray, levels: FloatArray) -> tuple[FloatArray, BoolArray]:
        # ĉ_α(θ), and which θ (N,) lie outside the calibrated range, where an infinite
        # statistic excludes θ whatever ĉ_α(θ) (spec §4); each distinct θ is evaluated once
        if isinstance(self.method, AtLevels):
            # also for sets.contains, whose sets' public levels may have been changed
            levels = check_levels(levels, self.method.levels)
        distinct, inverse = distinct_rows(theta)
        values, g = np.empty((len(distinct), len(levels))), len(self.nuisance_points)
        for rows in blocks(len(distinct), g * len(levels)):
            pairs = with_nuisance(distinct[rows], self.nuisance_points)
            cutoffs = self.method.critical_values(pairs, levels)
            values[rows] = cutoffs.reshape(-1, g, len(levels)).max(axis=1)
        outside = self.extrapolation.warn(distinct, self.nuisance_points)
        if self.atoms is not None:
            values = self.atoms.project(values, distinct, cast(AtLevels | PValue, self.method))
        values = values[inverse]
        warn_infinite(values)
        return values, outside[inverse]

    def pvalues(self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None) -> FloatArray:
        # p̂ of t (..., N) at θ (N, p), each θ shared by the leading axes; with uniform
        # draws u of t's shape, the smoothed conformal p-value
        rows = t.reshape(-1, len(theta))
        read, values = rows, np.empty_like(rows)
        if self.atoms is not None:
            # "pvalue" reads Ĝ below each value of a discrete statistic (spec §7.2), at
            # points that the p-values then replace
            read = values
            for columns, below, value, _ in self.atoms.around(rows, theta):
                values[:, columns] = cast(PValue, self.method).discrete_points(
                    rows[:, columns], below, value
                )
        draws = None if u is None else u.reshape(rows.shape)
        # whole columns, so that the method is evaluated once at each θ
        for block in blocks(len(theta), len(rows)):
            values[:, block] = self._largest_pvalues(
                read[:, block], theta[block], None if draws is None else draws[:, block]
            )
        distinct, inverse = distinct_rows(theta)
        outside = self.extrapolation.warn(distinct, self.nuisance_points)
        values[np.isposinf(rows) & outside[inverse]] = 0
        return values.reshape(t.shape)

    def _largest_pvalues(
        self, t: FloatArray, theta: FloatArray, u: FloatArray | None
    ) -> FloatArray:
        # the maximum over the nuisance grid of p̂ of t (R, C) at θ (C, p), in blocks of the
        # grid, g points at a time
        values = np.full(t.shape, -np.inf)
        for block in blocks(len(self.nuisance_points), t.size):
            nuisance = self.nuisance_points[block]
            g = len(nuisance)
            draws = None if u is None else np.repeat(u, g, axis=1)
            p = self.method.pvalues(np.repeat(t, g, axis=1), with_nuisance(theta, nuisance), draws)
            values = np.maximum(values, p.reshape(*t.shape, g).max(axis=2))
        return values

    def accepts(
        self, t: FloatArray, theta: FloatArray, levels: FloatArray, u: FloatArray | None = None
    ) -> BoolArray:
        # λ ≤ ĉ_α(θ) or p̂ > α for t (..., N) at θ (N, p), randomized with draws u of t's
        # shape: shape (..., k, N)
        if not isinstance(self.method, AtLevels):
            return _above(self.pvalues(t, theta, u), levels)
        cutoffs, outside = self._cutoffs(theta, levels)
        excluded = np.isposinf(t) & outside
        return np.asarray((t[..., None, :] <= cutoffs.T) & ~excluded[..., None, :])

    def shared(self, theta: FloatArray) -> int:
        # how many rows of θ (n, p) were among the calibration's (spec §11.3)
        keys, known = row_keys(theta), self.theta_keys
        calibration = known.view(np.float64).reshape(-1, theta.shape[1])
        rounded, known_rounded = _in_float32(theta), _in_float32(calibration)
        if (rounded != theta).any() and (known_rounded != calibration).any():
            return int(np.isin(keys, known).sum())
        # Independent draws also repeat a value in float32. For n and m draws of any two laws
        # p and q on its values, the n m Σpq repeats expected between the sets are at most the
        # (n² Σp² + m² Σq²)/2 expected within them, so at most half of all repeats, up to
        # chance, are between
        keys, known = row_keys(rounded), np.unique(row_keys(known_rounded))
        distinct = np.unique(keys)
        between = int(np.isin(distinct, known).sum())
        within = self.n + len(theta) - len(known) - len(distinct)
        if special.bdtrc(between - 1, between + within, 0.5) > _REUSE_ERROR:
            return 0
        return int(np.isin(keys, known).sum())

    def warn_budget(self, levels: FloatArray | None) -> None:
        # the calibration's dimension is p + q under nuisance="max", else p
        warn_budget(self.method, levels, self.n, self.inputs.dim + self.nuisance_points.shape[1])

    def membership(
        self, x: Any, batch_size: int | None, u: FloatArray | None = None
    ) -> "Membership":
        # of a copy of x, whose buffer the caller may reuse
        owned = x.detach().clone() if from_package(x, "torch") else read_only(np.array(x))
        return Membership(self, owned, batch_size, u)


class Membership:
    # whether θᵢ is in the set of observation i, decided at θᵢ itself (spec §2.6), for
    # ConfidenceSets.contains, with the observation's own uniform draw u of a randomized
    # test; a class, so that sets pickle with their calibration
    def __init__(self, fitted: Fitted, x: Any, batch_size: int | None, u: FloatArray | None):
        self.fitted, self.x, self.batch_size, self.u = fitted, x, batch_size, u

    def __getitem__(self, rows: Any) -> "Membership":
        u = None if self.u is None else self.u[rows]
        return Membership(self.fitted, take(self.x, rows), self.batch_size, u)

    def parameters(self, theta: Any) -> FloatArray:
        return self.fitted.inputs.parameters(theta)

    def shared(self, theta: FloatArray) -> int:
        return self.fitted.shared(theta)

    def warn_budget(self, levels: FloatArray) -> None:
        self.fitted.warn_budget(levels)

    def __call__(self, theta: FloatArray, levels: FloatArray, rng: Any) -> BoolArray:
        statistic = cast(Statistic, self.fitted.statistic)
        t = statistic.paired(theta, self.x, batch_size=self.batch_size, rng=rng)
        return self.fitted.accepts(t, theta, levels, self.u).T
