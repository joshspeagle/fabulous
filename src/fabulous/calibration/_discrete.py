from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from fabulous._arrays import FloatArray, blocks, distinct_rows, from_package, take
from fabulous.calibration._base import AtLevels
from fabulous.calibration._pvalue import PValue
from fabulous.statistics import Statistic


@dataclass(frozen=True, eq=False)
class Atoms:
    # the values of a discrete statistic at the distinct calibration observations, at any θ
    statistic: Statistic
    observations: Any

    def thinned(self, most: int) -> "Atoms":
        # with at most that many of the observations, evenly spaced in their order
        n = len(self.observations)
        if n <= most:
            return self
        return Atoms(self.statistic, take(self.observations, np.arange(most) * n // most))

    def project(
        self, values: FloatArray, theta: FloatArray, method: AtLevels | PValue
    ) -> FloatArray:
        # each cutoff (N, k) at θ (N, p) moves relative to the values of the discrete
        # statistic at θ, by the method's rule (spec §7.2, S15); a cutoff above every
        # value, or infinite, stays where it is
        cutoffs = values.T
        moved = np.empty_like(cutoffs)
        for columns, below, above in self.around(cutoffs, theta):
            moved[:, columns] = method.discrete_cutoffs(cutoffs[:, columns], below, above)
        keep = ~np.isfinite(moved) | np.isposinf(cutoffs)
        return np.where(keep, cutoffs, moved).T

    def around(
        self, t: FloatArray, theta: FloatArray
    ) -> Iterator[tuple[npt.NDArray[np.intp], FloatArray, FloatArray]]:
        # the largest value of λ(xᵢ; θ) over the distinct calibration observations below
        # each t (R, N) at θ (N, p), −inf where none, and the smallest at least t, inf
        # where none: in blocks (columns of t, below, above), so that the search and what
        # the caller computes from it stay bounded, with the statistic evaluated once at
        # each distinct θ
        distinct, inverse = distinct_rows(theta)
        # the columns of t at each distinct θ
        order, ends = np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))
        groups = np.split(order, ends[:-1])
        for block in blocks(len(distinct), max(len(self.observations), len(t))):
            # λ(xᵢ; θ) in order at each θ, (C, n), between −inf and inf; sorted in a copy,
            # since a statistic may keep the array it returns
            atoms = np.sort(self.statistic.grid(distinct[block], self.observations).T, axis=1)
            columns = np.concatenate(groups[block])
            index = np.hstack(
                [np.searchsorted(a, t[:, g]) for a, g in zip(atoms, groups[block], strict=True)]
            )
            padded = np.pad(atoms, ((0, 0), (1, 1)), constant_values=((-np.inf, np.inf),))
            row = inverse[columns] - block.start
            yield columns, padded[row, index], padded[row, index + 1]


def distinct_observations(x: Any) -> Any:
    if from_package(x, "torch"):
        import torch

        return torch.unique(x, dim=0)
    return np.unique(x, axis=0)
