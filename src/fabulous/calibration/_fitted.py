from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from sklearn.utils import gen_batches

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_observations,
    distinct_rows,
    from_package,
    read_only,
    row_keys,
    take,
    with_nuisance,
)
from fabulous.calibration._base import AtLevels, Method
from fabulous.calibration._budget import warn_budget, warn_infinite
from fabulous.calibration._conformal import Conformal, Partition, smoothed_pvalues
from fabulous.calibration._discrete import BLOCK_ENTRIES, Atoms
from fabulous.calibration._extrapolation import Extrapolation
from fabulous.calibration._pvalue import PValue
from fabulous.calibration._settings import check_levels
from fabulous.results import _above
from fabulous.statistics import Statistic


@dataclass(frozen=True, eq=False)
class Fitted:
    # all that inference uses of one fit. A refit makes another, so sets that hold this
    # one keep the calibration they were computed with
    method: Method
    statistic: Statistic | None
    # a discrete statistic's values, by which cutoffs and p-values are placed, else None
    atoms: Atoms | None
    dim: int
    n: int
    # the nuisance grid (g, q), one point of dimension 0 without nuisances
    nuisance_points: FloatArray
    extrapolation: Extrapolation
    # the calibration θ, by row, for the data-reuse check of the diagnostics (§11.3)
    theta_keys: npt.NDArray[np.void]

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        # ĉ_α(θ) at θ (N, p), (N, k), the maximum over the nuisance grid; each distinct θ
        # is evaluated once
        if isinstance(self.method, AtLevels):
            # also for sets.contains, whose sets' public levels may have been changed
            check_levels(levels, self.method.levels)
        distinct, inverse = distinct_rows(theta)
        pairs = with_nuisance(distinct, self.nuisance_points)
        values = self.method.critical_values(pairs, levels)
        values = values.reshape(len(distinct), -1, values.shape[1]).max(axis=1)
        self.extrapolation.warn(pairs, len(self.nuisance_points))
        if self.atoms is not None:
            values = self.atoms.project(values, distinct, cast(AtLevels | PValue, self.method))
        values = values[inverse]
        warn_infinite(values)
        return values

    def pvalues(self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None) -> FloatArray:
        # p̂ of t (..., N) at θ (N, p), each θ shared by the leading axes; with uniform
        # draws u of t's shape, the smoothed conformal p-value
        rows = t.reshape(-1, len(theta))
        if self.atoms is None:
            draws = None if u is None else u.reshape(rows.shape)
            values = self._largest_pvalues(rows, theta, draws)
        else:
            values = self._discrete_pvalues(rows, theta, self.atoms)
        pairs = with_nuisance(distinct_rows(theta)[0], self.nuisance_points)
        self.extrapolation.warn(pairs, len(self.nuisance_points))
        return values.reshape(t.shape)

    def _discrete_pvalues(self, t: FloatArray, theta: FloatArray, atoms: Atoms) -> FloatArray:
        # "pvalue" reads Ĝ below each value of a discrete statistic (spec §7.2), and p̂ is
        # 1 at a value with none below it
        points = cast(PValue, self.method).discrete_points(t, atoms.around(t, theta)[0])
        smallest = np.isneginf(points)
        values = self._largest_pvalues(np.where(smallest, t, points), theta, None)
        return np.where(smallest, 1.0, values)

    def _largest_pvalues(
        self, t: FloatArray, theta: FloatArray, u: FloatArray | None
    ) -> FloatArray:
        # the maximum over the nuisance grid, of size g, of p̂ of t (R, N) at θ (N, p). In
        # blocks of rows, so that the tiled parameters stay bounded, as in the statistic's
        # evaluation
        points, g = with_nuisance(theta, self.nuisance_points), len(self.nuisance_points)
        values = np.empty_like(t)
        for block in gen_batches(len(t), max(1, BLOCK_ENTRIES // len(points))):
            tiled = np.tile(points, (block.stop - block.start, 1))
            repeated = np.repeat(t[block], g, axis=1).ravel()
            if u is None:
                p = self.method.pvalues(repeated, tiled)
            else:
                method = cast(Conformal | Partition, self.method)
                p = smoothed_pvalues(
                    method, repeated, tiled, np.repeat(u[block], g, axis=1).ravel()
                )
            values[block] = p.reshape(-1, len(theta), g).max(axis=2)
        return values

    def accepts(
        self, t: FloatArray, theta: FloatArray, levels: FloatArray, u: FloatArray | None = None
    ) -> BoolArray:
        # λ ≤ ĉ_α(θ) or p̂ > α for t (..., N) at θ (N, p), randomized with draws u of t's
        # shape: shape (..., k, N)
        if not isinstance(self.method, AtLevels):
            return _above(self.pvalues(t, theta, u), levels)
        return np.asarray(t[..., None, :] <= self.critical_values(theta, levels).T)

    def shared(self, theta: FloatArray) -> int:
        # how many rows of θ (n, p) were among the calibration's (spec §11.3)
        return int(np.isin(row_keys(theta), self.theta_keys).sum())

    def warn_budget(self, levels: FloatArray | None) -> None:
        # the calibration's dimension is p + q under nuisance="max", else p
        warn_budget(self.method, levels, self.n, self.dim + self.nuisance_points.shape[1])

    def membership(
        self, x: Any, batch_size: int | None, u: FloatArray | None = None
    ) -> "Membership":
        # of a copy of x, whose buffer the caller may reuse
        x = as_observations("x", x)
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

    def shared(self, theta: FloatArray) -> int:
        return self.fitted.shared(theta)

    def warn_budget(self, levels: FloatArray) -> None:
        self.fitted.warn_budget(levels)

    def __call__(self, theta: FloatArray, levels: FloatArray, rng: Any) -> BoolArray:
        statistic = cast(Statistic, self.fitted.statistic)
        t = statistic.paired(theta, self.x, batch_size=self.batch_size, rng=rng)
        return self.fitted.accepts(t, theta, levels, self.u).T
