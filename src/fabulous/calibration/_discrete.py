from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.utils import gen_batches

from fabulous._arrays import FloatArray, from_package, row_keys
from fabulous.calibration._base import AtLevels
from fabulous.calibration._pvalue import PValue
from fabulous.statistics import Statistic

# the evaluations over the calibration observations, and those over the nuisance grid, hold
# about 2²³ entries at a time, 64 MB
BLOCK_ENTRIES = 2**23


@dataclass(frozen=True, eq=False)
class Atoms:
    # the values of a discrete statistic at the distinct calibration observations, at any θ
    statistic: Statistic
    observations: Any

    def project(
        self, values: FloatArray, theta: FloatArray, method: AtLevels | PValue
    ) -> FloatArray:
        # each cutoff (N, k) at θ (N, p) moves relative to the values of the discrete
        # statistic at θ, by the method's rule (spec §7.2, S15); a cutoff above every
        # value, or infinite, stays where it is
        cutoffs = values.T
        below, above = self.around(cutoffs, theta)
        moved = method.discrete_cutoffs(cutoffs, below, above)
        keep = ~np.isfinite(moved) | np.isposinf(cutoffs)
        return np.where(keep, cutoffs, moved).T

    def around(self, t: FloatArray, theta: FloatArray) -> tuple[FloatArray, FloatArray]:
        # the largest value of λ(xᵢ; θ) over the distinct calibration observations below
        # each t (R, N) at θ (N, p), −inf where none, and the smallest at least t, inf
        # where none; in blocks of distinct θ and of t, so that the values and the
        # search stay bounded
        distinct, inverse = distinct_rows(theta)
        below, above = np.empty_like(t), np.empty_like(t)
        for columns in gen_batches(len(distinct), max(1, BLOCK_ENTRIES // len(self.observations))):
            # λ(xᵢ; θ), (n_distinct, C)
            atoms = self.statistic.grid(distinct[columns], self.observations)
            mine = np.flatnonzero((inverse >= columns.start) & (inverse < columns.stop))
            for rows in gen_batches(len(t), max(1, BLOCK_ENTRIES // len(mine))):
                found = _neighbors(t[rows][:, mine], atoms, inverse[mine] - columns.start)
                below[rows, mine], above[rows, mine] = found
        return below, above


def distinct_rows(theta: FloatArray) -> tuple[FloatArray, npt.NDArray[np.intp]]:
    # the distinct rows of θ, and the index of each row among them
    _, first, inverse = np.unique(row_keys(theta), return_index=True, return_inverse=True)
    return theta[first], inverse


def distinct_observations(x: Any) -> Any:
    if from_package(x, "torch"):
        import torch

        return torch.unique(x, dim=0)
    return np.unique(x, axis=0)


def _neighbors(
    t: FloatArray, atoms: FloatArray, column: npt.NDArray[np.intp]
) -> tuple[FloatArray, FloatArray]:
    # for each t (R, M), the largest of the atoms (n, C) of its column column[j] below t
    # (−inf where none) and the smallest at least t (inf where none), by one search
    # over the atoms sorted by (column, value): O((nC + RM) log(nC + RM)), where a
    # comparison of every t with every atom would cost n · R · M
    n = len(atoms)
    ordered = np.sort(atoms, axis=0).T.ravel()
    _, ranks = np.unique(np.concatenate([ordered, t.ravel()]), return_inverse=True)
    span = ranks.max() + 1
    keys = np.repeat(np.arange(atoms.shape[1]), n) * span + ranks[: ordered.size]
    queries = column * span + ranks[ordered.size :].reshape(t.shape)
    index = np.searchsorted(keys, queries)
    has_below = (index > 0) & ((index - 1) // n == column)
    has_above = (index < keys.size) & (index // n == column)
    below = np.where(has_below, ordered[np.maximum(index - 1, 0)], -np.inf)
    above = np.where(has_above, ordered[np.minimum(index, keys.size - 1)], np.inf)
    return below, above
