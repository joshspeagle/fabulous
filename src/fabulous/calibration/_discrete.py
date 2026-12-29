from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from fabulous._arrays import FloatArray, blocks, distinct_rows, from_package, take
from fabulous.calibration._base import AtLevels
from fabulous.calibration._pvalue import PValue
from fabulous.statistics import Statistic

# The rounding of a discrete statistic's value, relative to its size: 64 units of roundoff of
# float32 (DECISIONS #203). Values closer than 16 units of float64 are copies of one
_TOLERANCE = 64 * float(np.finfo(np.float32).eps)
_COPIES = 16 * float(np.finfo(np.float64).eps)


@dataclass(frozen=True, eq=False)
class Atoms:
    # the values of a discrete statistic at the distinct calibration observations, at any θ
    statistic: Statistic
    observations: Any
    # the typical size of the statistic, below which a value is rounded as one of that size
    typical: float

    def thinned(self, most: int) -> "Atoms":
        # with at most that many of the observations, evenly spaced in their order
        n = len(self.observations)
        if n <= most:
            return self
        rows = np.arange(most) * n // most
        return Atoms(self.statistic, take(self.observations, rows), self.typical)

    def project(
        self, values: FloatArray, theta: FloatArray, method: AtLevels | PValue
    ) -> FloatArray:
        # each cutoff (N, k) at θ (N, p) moves relative to the values of the discrete
        # statistic at θ, by the method's rule (spec §7.2, S15); an infinite cutoff stays
        infinite = np.isposinf(values.T)
        cutoffs = np.where(infinite, 0.0, values.T)
        moved = np.empty_like(cutoffs)
        for columns, *values_near in self.around(cutoffs, theta):
            moved[:, columns] = method.discrete_cutoffs(cutoffs[:, columns], *values_near)
        return np.where(infinite, np.inf, moved).T

    def around(
        self, t: FloatArray, theta: FloatArray
    ) -> Iterator[tuple[npt.NDArray[np.intp], FloatArray, FloatArray, FloatArray]]:
        # for each t (R, N) at θ (N, p), the smallest value of λ(xᵢ; θ) over the distinct
        # calibration observations whose edge is at least t, inf where none, that edge, and the
        # next lower value, −inf where none: in blocks (columns of t, below, value, edge), so
        # that the search and what the caller computes from it stay bounded, with the statistic
        # evaluated once at each distinct θ
        distinct, inverse = distinct_rows(theta)
        # the columns of t at each distinct θ
        order, ends = np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))
        groups = np.split(order, ends[:-1])
        for block in blocks(len(distinct), max(len(self.observations), len(t))):
            # λ(xᵢ; θ) in order at each θ, (C, n), between −inf and inf; sorted in a copy,
            # since a statistic may keep the array it returns
            atoms = np.sort(self.statistic.grid(distinct[block], self.observations).T, axis=1)
            edges = upper_edges(atoms, self.typical)
            columns = np.concatenate(groups[block])
            index = np.hstack(
                [np.searchsorted(e, t[:, g]) for e, g in zip(edges, groups[block], strict=True)]
            )
            padded = np.pad(atoms, ((0, 0), (1, 1)), constant_values=((-np.inf, np.inf),))
            edges = np.pad(edges, ((0, 0), (0, 1)), constant_values=np.inf)
            row = inverse[columns] - block.start
            yield columns, padded[row, index], padded[row, index + 1], edges[row, index]


def upper_edges(values: FloatArray, typical: float) -> FloatArray:
    # the largest t that counts as each of the values of a discrete statistic, sorted along the
    # last axis: the value plus the tolerance, or half the gap to the next value, if smaller.
    # The tolerance is relative to the value's own size, so that one large value does not widen
    # it elsewhere, and at least to the typical one, since a value near 0 is a difference of
    # larger ones
    size = np.maximum(np.where(np.isfinite(values), np.abs(values), 0), typical)
    with np.errstate(invalid="ignore"):
        gap = np.diff(values, axis=-1, append=np.inf)
    copies = gap <= _COPIES * size
    reach = np.fmin(_TOLERANCE * size, gap / 2)
    edges = np.where(copies, np.inf, values + reach)
    # a copy has the edge of the last one
    return np.asarray(np.minimum.accumulate(edges[..., ::-1], axis=-1)[..., ::-1])


def distinct_observations(x: Any) -> Any:
    if from_package(x, "torch"):
        import torch

        return torch.unique(x, dim=0)
    return np.unique(x, axis=0)
