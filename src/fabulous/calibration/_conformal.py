from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats
from sklearn.tree import DecisionTreeRegressor

from fabulous._arrays import FloatArray, miscoverage
from fabulous.calibration._base import BISECTIONS, AtLevels, Method, seed
from fabulous.calibration._quantile import Quantile

# "quantile_conformal" fits on all but one of 5 folds: CV+ with K = 5, as in the
# experiment that compared it (notes/experiments/2026-12-07-crossfit-cqr); its coverage
# bound 1 − 2α − √(2/n) does not depend on K (Barber et al. 2021, Theorem 4)
_FOLDS = 5


class QuantileConformal(AtLevels):
    # CV+ (Barber, Candès, Ramdas & Tibshirani 2021, Eq. 11, one-sided as in their
    # Appendix A): q̂₋ₖ is "quantile" fitted without fold k, sᵢ = tᵢ − q̂₋ₖ₍ᵢ₎(θᵢ), and
    # ĉ_α(θ) is the ⌈(1 − α)(n + 1)⌉-th smallest of q̂₋ₖ₍ᵢ₎(θ) + sᵢ over the n pairs.
    # The theorem takes folds of equal size n/K (their §3), so the n mod K pairs left
    # over join every fold's training set and are never scored: the scored pairs and a
    # new one are still exchangeable given them, and n becomes K⌊n/K⌋
    name = "quantile_conformal"

    def __init__(self, levels: FloatArray, estimator: Any):
        self.levels = levels
        # each fold clones the learner afresh, so the folds share no fit
        self.fits = [Quantile(levels, estimator) for _ in range(_FOLDS)]

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "AtLevels":
        if len(t) < _FOLDS:
            raise ValueError(
                f'method "quantile_conformal" needs at least {_FOLDS} calibration pairs, '
                f"one per fold, got {len(t)}"
            )
        order = rng.permutation(len(t))
        size = len(t) // _FOLDS
        self.ranks = _conformal_ranks(_FOLDS * size, self.levels)
        self.scores = []
        for fold, fitted in zip(
            order[: _FOLDS * size].reshape(_FOLDS, size), self.fits, strict=True
        ):
            rest = np.ones(len(t), dtype=bool)
            rest[fold] = False
            fitted.fit(theta[rest], t[rest], rng)
            self.scores.append(np.sort(t[fold, None] - fitted.predict(theta[fold]), axis=0))
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        fitted = [each.predict(theta) for each in self.fits]
        values = np.column_stack(
            [
                _kth_of_shifted([f[:, j] for f in fitted], [s[:, j] for s in self.scores], rank)
                for j, rank in enumerate(self.ranks)
            ]
        )
        # monotone in the level by a running maximum, which only raises a cutoff, so each
        # level keeps its own CV+ guarantee; sorting, as "quantile" does, could lower one
        values = np.maximum.accumulate(values, axis=1)
        return values[:, np.searchsorted(self.levels, levels)]


class Conformal(Method):
    name = "marginal_conformal"

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Conformal":
        self.sorted = np.sort(t)
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        return np.tile(_conformal_cutoffs(self.sorted, levels), (len(theta), 1))

    def pvalues(self, t: FloatArray, theta: FloatArray, *, strict: bool = False) -> FloatArray:
        return _conformal_pvalues(self.sorted, t, strict)

    def neighborhoods(self, p: int) -> int:
        return 1


class Partition(Method):
    name = "partition"

    def __init__(self, levels: FloatArray, estimator: Any):
        super().__init__(levels, estimator)
        # S8: each cell's conformal half holds max(100, ⌈20/α_min⌉) pairs, α_min the
        # smallest α of the levels
        self.min_cell_size = max(100, int(np.ceil(20 / float(miscoverage(levels.max())))))

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Partition":
        # the tree and the conformal quantiles use disjoint halves (spec §7.5)
        order = rng.permutation(len(t))
        tree_half, conformal_half = order[: len(t) // 2], order[len(t) // 2 :]
        # ranks are finite where t is not, and the tree's splits depend only on them
        self.tree = DecisionTreeRegressor(
            min_samples_leaf=self.min_cell_size, random_state=seed(rng)
        ).fit(theta[tree_half], stats.rankdata(t[tree_half]))
        counts = np.asarray(self.tree.decision_path(theta[conformal_half]).sum(axis=0)).ravel()
        self.cell_of = self._cells(counts)
        cells = self.cell_of[self.tree.apply(theta[conformal_half])]
        values = t[conformal_half]
        by_cell = values[np.lexsort((values, cells))]
        self.sorted = np.split(by_cell, np.cumsum(np.bincount(cells))[:-1])
        return self

    def _cells(self, counts: np.ndarray) -> np.ndarray:
        # a node is split into its children only when both hold at least min_cell_size
        # pairs of the conformal half, so small leaves merge with their siblings
        tree = self.tree.tree_
        cell_of = np.zeros(tree.node_count, dtype=np.intp)
        n_cells = 1
        for node in range(tree.node_count):  # children follow their parent
            left, right = tree.children_left[node], tree.children_right[node]
            if left < 0:
                continue
            if min(counts[left], counts[right]) >= self.min_cell_size:
                cell_of[left], cell_of[right] = cell_of[node], n_cells
                n_cells += 1
            else:
                cell_of[left] = cell_of[right] = cell_of[node]
        return cell_of

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        cells = self.cell_of[self.tree.apply(theta)]
        table = np.stack([_conformal_cutoffs(values, levels) for values in self.sorted])
        return np.asarray(table[cells], np.float64)

    def pvalues(self, t: FloatArray, theta: FloatArray, *, strict: bool = False) -> FloatArray:
        cells = self.cell_of[self.tree.apply(theta)]
        values = np.empty(len(t))
        for cell in np.unique(cells):
            rows = cells == cell
            values[rows] = _conformal_pvalues(self.sorted[cell], t[rows], strict)
        return values

    def neighborhoods(self, p: int) -> int:
        return len(self.sorted)


def smoothed_pvalues(
    method: Conformal | Partition, t: FloatArray, theta: FloatArray, u: FloatArray
) -> FloatArray:
    # p = P̂(Λ > t) + u · P̂(Λ = t) (spec §7.2), with one uniform draw u per row
    at_least = method.pvalues(t, theta)
    beyond = method.pvalues(t, theta, strict=True)
    return beyond + u * (at_least - beyond)


def _kth_of_shifted(
    shifts: list[FloatArray], sorted_values: list[FloatArray], k: int
) -> FloatArray:
    # at each of m points, the k-th smallest of {shifts[f][point] + v : v in
    # sorted_values[f]} over the groups f, ±inf where it is infinite. The count of
    # values at most c, by searchsorted of c − shift, brackets it, and the bisection
    # closes the bracket to 2⁻⁶⁰ of its width: O(groups · m · log n) per step, against
    # the O(m · n) of sorting each point's values. The upper end is returned, so a
    # cutoff errs only upward, by that width and the rounding margin
    m = len(shifts[0])
    finite = [values[np.isfinite(values)] for values in sorted_values]
    if not any(len(values) for values in finite):
        lowest = sum(int(np.isneginf(values).sum()) for values in sorted_values)
        return np.full(m, -np.inf if lowest >= k else np.inf)

    def count(at: FloatArray) -> np.ndarray:
        total = np.zeros(m, np.intp)
        for shift, values in zip(shifts, sorted_values, strict=True):
            total += np.searchsorted(values, at - shift, side="right")
        return total

    pairs = [(shift, v) for shift, v in zip(shifts, finite, strict=True) if len(v)]
    smallest = np.min([shift + v[0] for shift, v in pairs], axis=0)
    largest = np.max([shift + v[-1] for shift, v in pairs], axis=0)
    # beyond the rounding of shift + v and of c − shift, so that the bracket holds them
    scale = np.max([np.abs(shift) + max(abs(v[0]), abs(v[-1])) for shift, v in pairs], axis=0)
    margin = 8 * np.finfo(np.float64).eps * scale + np.finfo(np.float64).tiny
    low, high = smallest - margin, largest + margin
    reach, below = count(high) >= k, count(low) >= k
    for _ in range(BISECTIONS):
        middle = low + (high - low) / 2
        enough = count(middle) >= k
        low, high = np.where(enough, low, middle), np.where(enough, middle, high)
    # raised by the margin, so that rounding never puts the cutoff below the value it
    # stands for, as at an atom of the statistic (as "quantile" does, #103)
    raised = np.where(reach, high + margin, np.inf)
    return np.asarray(np.where(below, -np.inf, raised), np.float64)


def _conformal_ranks(n: int, levels: FloatArray) -> npt.NDArray[np.intp]:
    # ⌈(n + 1)(1 − α)⌉; rounding the product removes its representation error
    # (75 · 0.68 = 51.00000000000001)
    return np.ceil(np.round((n + 1) * levels, 9)).astype(np.intp)


def _conformal_cutoffs(sorted_t: FloatArray, levels: FloatArray) -> FloatArray:
    # the ⌈(n + 1)(1 − α)⌉-th smallest statistic, +inf past n (spec §7.4)
    n = len(sorted_t)
    ranks = _conformal_ranks(n, levels)
    padded = np.append(sorted_t, np.inf)
    return np.asarray(padded[np.minimum(ranks, n + 1) - 1], np.float64)


def _conformal_pvalues(sorted_t: FloatArray, t: FloatArray, strict: bool) -> FloatArray:
    # (1 + #{tᵢ ≥ t}) / (n + 1), or, strict, #{tᵢ > t} / (n + 1): the smoothed conformal
    # p-value (Vovk et al. 2005) is the strict one plus U times their difference
    n = len(sorted_t)
    if strict:
        return np.asarray((n - np.searchsorted(sorted_t, t, side="right")) / (n + 1), np.float64)
    at_least = n - np.searchsorted(sorted_t, t, side="left")
    return np.asarray((1 + at_least) / (n + 1), np.float64)
