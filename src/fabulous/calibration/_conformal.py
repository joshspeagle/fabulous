from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats
from sklearn.tree import DecisionTreeRegressor

from fabulous._arrays import FloatArray, miscoverage
from fabulous.calibration._base import BISECTIONS, AtLevels, Method, seed, typical_size
from fabulous.calibration._discrete import upper_edges
from fabulous.calibration._quantile import NormalScores, Quantile

# "quantile_conformal" fits on all but one of 5 folds: CV+ with K = 5, as in the
# experiment that compared it (notes/experiments/2026-12-07-crossfit-cqr); its coverage
# bound 1 − 2α − √(2/n) does not depend on K (Barber et al. 2021, Theorem 4)
_FOLDS = 5


class QuantileConformal(AtLevels):
    # CV+ (Barber, Candès, Ramdas & Tibshirani 2021, Eq. 11, spec §7.2.1) on the scale of the
    # normal scores: with f₋ₖ the fit of "quantile" without fold k and g₋ₖ its map,
    # sᵢ = g₋ₖ₍ᵢ₎(tᵢ) − f₋ₖ₍ᵢ₎(θᵢ), and ĉ_α(θ) is the ⌈(1 − α)(n + 1)⌉-th smallest of
    # g₋ₖ₍ᵢ₎⁻¹(f₋ₖ₍ᵢ₎(θ) + sᵢ) over the n pairs scored, in folds of equal size.
    # A statistic above ĉ_α(θ) has a score above sᵢ for at least ⌈(1 − α)(n + 1)⌉ of the pairs
    # i, the event whose probability the theorem bounds, because g₋ₖ is constant below its
    # smallest value and strictly increasing from there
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
        scores = []
        for fold, fitted in zip(
            order[: _FOLDS * size].reshape(_FOLDS, size), self.fits, strict=True
        ):
            rest = np.ones(len(t), dtype=bool)
            rest[fold] = False
            fitted.fit(theta[rest], t[rest], rng)
            # an infinite statistic as the learners fit it
            held = np.minimum(fitted.map.forward(t[fold, None]), fitted.stand_in)
            scores.append(np.sort(held - fitted.predict_target(theta[fold]), axis=0))
        self.scores = np.stack(scores)
        self.threshold = min(float(f.map.inverse(np.array(f.threshold))) for f in self.fits)
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        maps = [each.map for each in self.fits]
        fitted = np.stack([each.predict_target(theta) for each in self.fits])
        values = np.column_stack(
            [
                _kth_of_mapped(maps, fitted[:, :, j], self.scores[:, :, j], rank)
                for j, rank in enumerate(self.ranks)
            ]
        )
        values = np.where(values >= self.threshold, np.inf, values)
        # monotone in the level by a running maximum, which only raises a cutoff, so each
        # level keeps its own CV+ guarantee; sorting, as "quantile" does, could lower one
        values = np.maximum.accumulate(values, axis=1)
        return values[:, np.searchsorted(self.levels, levels)]


class Conformal(Method):
    name = "marginal_conformal"

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Conformal":
        self.edges = _edges(np.sort(t), typical_size(t) if self.discrete else None)
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        return np.tile(_conformal_cutoffs(self.edges[1], levels), (len(theta), 1))

    def pvalues(self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None) -> FloatArray:
        return _conformal_pvalues(self.edges, t, u)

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
        typical = typical_size(t) if self.discrete else None
        self.edges = [
            _edges(own, typical) for own in np.split(by_cell, np.cumsum(np.bincount(cells))[:-1])
        ]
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
        table = np.stack([_conformal_cutoffs(upper, levels) for _, upper in self.edges])
        return np.asarray(table[cells], np.float64)

    def pvalues(self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None) -> FloatArray:
        cells = self.cell_of[self.tree.apply(theta)]
        values = np.empty_like(t)
        for cell in np.unique(cells):
            inside = cells == cell
            draws = None if u is None else u[..., inside]
            values[..., inside] = _conformal_pvalues(self.edges[cell], t[..., inside], draws)
        return values

    def neighborhoods(self, p: int) -> int:
        return len(self.edges)


def _kth_of_mapped(
    maps: list[NormalScores], shifts: FloatArray, sorted_scores: FloatArray, k: int
) -> FloatArray:
    # at each of m points, the k-th smallest of {g_f⁻¹(shifts[f, point] + s) : s in
    # sorted_scores[f]} over the folds f, whose map is g_f; +inf where it is infinite. The
    # count of values at most c, that of the scores s ≤ g_f(c) − shift by searchsorted,
    # brackets it, and the bisection closes the bracket to 2⁻⁶⁰ of its width:
    # O(folds · m · log n) per step, against the O(m · n) of sorting each point's values. The
    # upper end is returned. A shift + s below every score of g_f counts as below every c,
    # where g_f⁻¹ gives the smallest value, so the result can be less than the k-th smallest.
    # CV+ stays valid, since every statistic has a score above that shift + s, and the
    # bracket keeps the cutoff at or above the smallest statistic. The margin, beyond the
    # rounding of g_f(c) − shift, makes a cutoff err only upward
    finite = [scores[np.isfinite(scores)] for scores in sorted_scores]
    if k > sum(len(scores) for scores in finite):
        return np.full(shifts.shape[1], np.inf)
    eps, tiny = np.finfo(np.float64).eps, np.finfo(np.float64).tiny
    folds = [
        (g, shift + 8 * eps * (np.abs(shift) + max(abs(s[0]), abs(s[-1]))) + tiny, s)
        for g, shift, s in zip(maps, shifts, finite, strict=True)
        if len(s)
    ]
    low = np.min([g.inverse(shift + s[0]) for g, shift, s in folds], axis=0)
    high = np.max([g.inverse(shift + s[-1]) for g, shift, s in folds], axis=0)
    high = high + 8 * eps * np.abs(high) + tiny
    for _ in range(BISECTIONS):
        middle = low + (high - low) / 2
        count = sum(
            np.searchsorted(s, g.forward(middle) - shift, side="right") for g, shift, s in folds
        )
        low, high = np.where(count >= k, low, middle), np.where(count >= k, middle, high)
    return high


def _conformal_ranks(n: int, levels: FloatArray) -> npt.NDArray[np.intp]:
    # ⌈(n + 1)(1 − α)⌉; rounding the product removes its representation error
    # (75 · 0.68 = 51.00000000000001)
    return np.ceil(np.round((n + 1) * levels, 9)).astype(np.intp)


def _edges(sorted_t: FloatArray, typical: float | None) -> tuple[FloatArray, FloatArray]:
    # the smallest and the largest t that tie with each statistic: the statistic itself, unless
    # the statistic is discrete, with a typical size, whose ties are exact only up to rounding
    if typical is None:
        return sorted_t, sorted_t
    return -upper_edges(-sorted_t[::-1], typical)[::-1], upper_edges(sorted_t, typical)


def _conformal_cutoffs(sorted_t: FloatArray, levels: FloatArray) -> FloatArray:
    # the ⌈(n + 1)(1 − α)⌉-th smallest statistic, +inf past n (spec §7.4)
    n = len(sorted_t)
    ranks = _conformal_ranks(n, levels)
    padded = np.append(sorted_t, np.inf)
    return np.asarray(padded[np.minimum(ranks, n + 1) - 1], np.float64)


def _conformal_pvalues(
    edges: tuple[FloatArray, FloatArray], t: FloatArray, u: FloatArray | None
) -> FloatArray:
    # P̂(Λ ≥ t) = (1 + #{tᵢ ≥ t}) / (n + 1), or, with uniform draws u, the smoothed
    # P̂(Λ > t) + u · P̂(Λ = t), where P̂(Λ > t) = #{tᵢ > t} / (n + 1) (Vovk et al. 2005)
    lower, upper = edges
    n = len(upper)
    at_least = (1 + n - np.searchsorted(upper, t, side="left")) / (n + 1)
    if u is None:
        return np.asarray(at_least, np.float64)
    beyond = (n - np.searchsorted(lower, t, side="right")) / (n + 1)
    return np.asarray(beyond + u * (at_least - beyond), np.float64)
