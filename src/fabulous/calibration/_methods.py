import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeRegressor

from fabulous._arrays import FloatArray
from fabulous.warnings import CalibrationWarning

# The reference learners' setting (spec §7.6): the regularized setting of the benchmarks of
# issue #4, whose minimum leaf size is the smoothing that controls the local error (§2.2)
_BOOSTING = {
    "learning_rate": 0.05,
    "max_iter": 500,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 50,
    "early_stopping": True,
    "n_iter_no_change": 20,
    "validation_fraction": 0.1,
}
# "pvalue" draws each pair's cutoffs among its 50 nearest neighbors in θ (spec S13), five
# per pair (S7)
_NEIGHBORS = 50
_CUTOFFS = 5
# bisection steps for a critical value of "pvalue": 2⁻⁶⁰ of the range of the statistic,
# below float64 resolution
_BISECTIONS = 60


class _Method(ABC):
    # the fitted calibration of one method: critical values at levels, and p-values
    @abstractmethod
    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "_Method": ...

    @abstractmethod
    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray: ...

    @abstractmethod
    def pvalues(self, t: FloatArray, theta: FloatArray) -> FloatArray: ...

    # the number of neighborhoods the budget warning divides n by (spec §7.7)
    def neighborhoods(self, p: int) -> int:
        return int(10**p)


class Quantile(_Method):
    def __init__(self, levels: FloatArray, estimator: Callable[[float], Any] | None):
        self.levels, self.estimator = levels, estimator

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Quantile":
        target = _finite_target(t)
        self.models = []
        for level in self.levels:
            if self.estimator is None:
                model = HistGradientBoostingRegressor(
                    loss="quantile", quantile=level, random_state=_seed(rng), **_BOOSTING
                )
            else:
                model = self.estimator(float(level))
            self.models.append(model.fit(theta, target))
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        missing = levels[~np.isin(levels, self.levels)]
        if missing.size:
            fitted = ", ".join(f"{value:g}" for value in self.levels)
            raise ValueError(
                f"level {missing[0]:g} was not fitted; this calibrator has levels {fitted}"
            )
        values = np.column_stack([model.predict(theta) for model in self.models])
        values = np.asarray(values, np.float64)
        # rearrangement (Chernozhukov, Fernández-Val & Galichon 2010): sorting across the
        # fitted levels makes the cutoffs monotone in the level at each θ (fixes D-25)
        crossed = (np.diff(values, axis=1) < 0).any(axis=1)
        if crossed.any():
            warnings.warn(
                f"the quantile estimates crossed at {crossed.mean():.1%} of the parameter "
                "values and were rearranged; a larger calibration set reduces crossing",
                CalibrationWarning,
                stacklevel=4,
            )
            values = np.sort(values, axis=1)
        return values[:, np.searchsorted(self.levels, levels)]

    def pvalues(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        raise TypeError(
            'a "quantile" calibrator gives critical values at its fitted levels, not '
            'p-values; use method="pvalue", "conformal" or "partition" for p-values'
        )


class PValue(_Method):
    def __init__(self, estimator: Any):
        self.estimator = estimator

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "PValue":
        pairs, cutoffs = augment(theta, t, rng)
        features = np.column_stack([t[cutoffs].ravel(), theta[pairs.ravel()]])
        labels = (t[pairs] >= t[cutoffs]).ravel().astype(np.int64)
        if self.estimator is None:
            # Ĝ(τ ∣ θ) = P(T ≥ τ ∣ θ) is non-increasing in τ, the first feature
            model = HistGradientBoostingClassifier(
                monotonic_cst=[-1] + [0] * theta.shape[1], random_state=_seed(rng), **_BOOSTING
            )
        else:
            model = clone(self.estimator)
        self.model = model.fit(features, labels)
        self.column = int(np.flatnonzero(np.asarray(self.model.classes_) == 1)[0])
        finite = t[np.isfinite(t)]
        self.range = (float(finite.min()), float(finite.max()))
        if self.estimator is not None:
            self._check_monotone(features)
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        # c = inf{t : Ĝ(t ∣ θ) ≤ α}, by bisection over the calibration statistics' range:
        # Ĝ is non-increasing, so the set {Ĝ > α} is the values up to c
        low, high = self.range
        values = np.empty((len(theta), len(levels)))
        for column, level in enumerate(levels):
            alpha = 1 - level
            below = np.full(len(theta), low)
            above = np.full(len(theta), high)
            for _ in range(_BISECTIONS):
                middle = (below + above) / 2
                accepted = self._survival(middle, theta) > alpha
                below = np.where(accepted, middle, below)
                above = np.where(accepted, above, middle)
            # beyond the range Ĝ is extrapolated; where even the largest value is accepted,
            # so is every value
            values[:, column] = np.where(self._survival(above, theta) > alpha, np.inf, below)
        return values

    def pvalues(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        # an infinite statistic rules θ out (spec §4): its p-value is 0
        infinite = np.isposinf(t)
        values = self._survival(np.where(infinite, self.range[1], t), theta)
        return np.where(infinite, 0.0, values)

    def _survival(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        probability = self.model.predict_proba(np.column_stack([t, theta]))
        return np.asarray(probability[:, self.column], np.float64)

    def _check_monotone(self, features: FloatArray) -> None:
        # Ĝ must be non-increasing in τ for nested sets that are threshold sets in λ
        # (spec §2.2); checked at the augmented (τ, θ) of each pair, in order of τ
        tau = features[:, 0].reshape(-1, _CUTOFFS)
        order = np.argsort(tau, axis=1)
        survival = self.model.predict_proba(features)[:, self.column].reshape(tau.shape)
        increasing = (np.diff(np.take_along_axis(survival, order, axis=1), axis=1) > 0).any(axis=1)
        if increasing.any():
            warnings.warn(
                f"the estimator's survival function increases in the cutoff at "
                f"{increasing.mean():.1%} of the calibration parameters; a classifier "
                "monotone in its first feature gives nested threshold sets",
                CalibrationWarning,
                stacklevel=4,
            )


class Conformal(_Method):
    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Conformal":
        self.sorted = np.sort(t)
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        return np.broadcast_to(_conformal_cutoffs(self.sorted, levels), (len(theta), len(levels)))

    def pvalues(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        return _conformal_pvalues(self.sorted, t)

    def neighborhoods(self, p: int) -> int:
        return 1


class Partition(_Method):
    def __init__(self, levels: FloatArray | None):
        # S8: each cell's conformal half holds max(100, ⌈20/α_min⌉) pairs, α_min the
        # smallest requested α, 0.05 for p-values alone
        alpha = 1 - (levels.max() if levels is not None else 0.95)
        self.min_cell_size = max(100, ceil(20 / alpha))

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Partition":
        # the tree and the conformal quantiles use disjoint halves (spec §7.5)
        order = rng.permutation(len(t))
        tree_half, conformal_half = order[: len(t) // 2], order[len(t) // 2 :]
        # ranks are finite where t is not, and the tree's splits depend only on them
        self.tree = DecisionTreeRegressor(
            min_samples_leaf=self.min_cell_size, random_state=_seed(rng)
        ).fit(theta[tree_half], stats.rankdata(t[tree_half]))
        leaves = self.tree.apply(theta[conformal_half])
        self.cell_of = self._cells(leaves)
        cells = self.cell_of[leaves]
        self.sorted = [np.sort(t[conformal_half][cells == cell]) for cell in range(cells.max() + 1)]
        return self

    def _cells(self, leaves: np.ndarray) -> np.ndarray:
        # a node is split into its children only when both hold at least min_cell_size
        # pairs of the conformal half, so small leaves merge with their siblings
        tree = self.tree.tree_
        counts = np.bincount(leaves, minlength=tree.node_count)
        for node in range(tree.node_count - 1, -1, -1):  # children follow their parent
            if tree.children_left[node] >= 0:
                counts[node] = counts[tree.children_left[node]] + counts[tree.children_right[node]]
        cell_of = np.zeros(tree.node_count, dtype=np.intp)
        n_cells = 1
        for node in range(tree.node_count):
            children = tree.children_left[node], tree.children_right[node]
            if children[0] < 0:
                continue
            if min(counts[children[0]], counts[children[1]]) >= self.min_cell_size:
                cell_of[children[0]], cell_of[children[1]] = cell_of[node], n_cells
                n_cells += 1
            else:
                cell_of[children[0]] = cell_of[children[1]] = cell_of[node]
        return cell_of

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        cells = self.cell_of[self.tree.apply(theta)]
        table = np.stack([_conformal_cutoffs(values, levels) for values in self.sorted])
        return np.asarray(table[cells], np.float64)

    def pvalues(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        cells = self.cell_of[self.tree.apply(theta)]
        values = np.empty(len(t))
        for cell in np.unique(cells):
            rows = cells == cell
            values[rows] = _conformal_pvalues(self.sorted[cell], t[rows])
        return values

    def neighborhoods(self, p: int) -> int:
        return len(self.sorted)


def augment(
    theta: FloatArray, t: FloatArray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    # the pair index (n, 5) and the cutoff index (n, 5) of each augmented row: cutoffs are
    # the statistics of pairs among the 50 nearest neighbors of θᵢ, standardized per
    # coordinate, never pair i itself and never an infinite statistic (spec §7.3, S13)
    candidates = np.flatnonzero(np.isfinite(t))
    if len(candidates) < 2:
        raise ValueError("calibration needs at least two finite statistics for p-values")
    scale = theta.std(axis=0)
    z = (theta - theta.mean(axis=0)) / np.where(scale > 0, scale, 1)
    k = min(_NEIGHBORS + 1, len(candidates))
    index = NearestNeighbors(n_neighbors=k).fit(z[candidates])
    neighbors = candidates[index.kneighbors(z, return_distance=False)]
    # drop pair i where it is among its own neighbors, else the farthest neighbor
    own = neighbors == np.arange(len(t))[:, None]
    own[~own.any(axis=1), -1] = True
    neighbors = neighbors[~own].reshape(len(t), k - 1)
    picks = rng.integers(0, k - 1, size=(len(t), _CUTOFFS))
    pairs = np.repeat(np.arange(len(t))[:, None], _CUTOFFS, axis=1)
    return pairs, np.take_along_axis(neighbors, picks, axis=1)


def _conformal_cutoffs(sorted_t: FloatArray, levels: FloatArray) -> FloatArray:
    # the ⌈(n + 1)(1 − α)⌉-th smallest statistic, +inf past n (spec §7.4); the ceiling of
    # the float product rounds up on a representation error, the conservative side
    n = len(sorted_t)
    ranks = np.ceil((n + 1) * levels).astype(np.intp)
    padded = np.append(sorted_t, np.inf)
    return np.asarray(padded[np.minimum(ranks, n + 1) - 1], np.float64)


def _conformal_pvalues(sorted_t: FloatArray, t: FloatArray) -> FloatArray:
    # (1 + #{tᵢ ≥ t}) / (n + 1)
    n = len(sorted_t)
    at_least = n - np.searchsorted(sorted_t, t, side="left")
    return np.asarray((1 + at_least) / (n + 1), np.float64)


def _finite_target(t: FloatArray) -> FloatArray:
    # an infinite tᵢ becomes the largest finite statistic plus one: it still exceeds every
    # cutoff the regression could place among the finite values (spec §4)
    finite = np.isfinite(t)
    if not finite.any():
        raise ValueError("calibration needs at least one finite statistic")
    return np.where(finite, t, t[finite].max() + 1)


def ceil(value: float) -> int:
    # the ceiling of a count computed from α = 1 − level, which carries a representation
    # error (1 − 0.9 < 0.1): without the allowance, 20/α at 0.9 would round up to 201
    return math.ceil(value * (1 - 1e-12))


def _seed(rng: np.random.Generator) -> int:
    # scikit-learn takes an integer seed; drawing it from rng keeps one source of randomness
    return int(rng.integers(2**31 - 1))
