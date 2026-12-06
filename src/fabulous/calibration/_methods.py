import inspect
import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from fabulous._arrays import FloatArray, miscoverage, user_stacklevel
from fabulous.warnings import CalibrationWarning

# The reference learners' setting (spec §7.6): the regularized setting of the benchmarks of
# issue #4, whose minimum leaf size is the smoothing that controls the local error (§2.2);
# the coverage classifier of the diagnostics shares it (§10.1)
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
# points at which critical_values checks a given estimator's Ĝ for increases over the
# bisection's range: as many as the bisection's steps, so the check at most doubles its cost
_CHECKS = 60
# a given quantile learner of level 1 − α leaves at most α of its training statistics
# strictly above its fit and at least α at or above it (the pinball loss's first-order
# condition); it warns when that bracket misses the band whose odds are within a factor
# of 2 of α's, widened by 4 binomial standard deviations √(α(1 − α)/n), which catches
# the wrong loss or level but not a poor fit (DECISIONS #49)
_ODDS_FACTOR = 2.0
_DEVIATIONS = 4.0
# fitted values within this fraction of the statistics' scale count as ties
_TIE = 1e-9


QUANTILE_PVALUES = (
    'a "quantile" calibrator gives critical values at its fitted levels, not p-values; '
    'use method="pvalue", "conformal" or "partition" for p-values'
)


class _Method(ABC):
    # one method's calibration; the constructor validates the method's own options
    def __init__(self, levels: FloatArray, estimator: Any):
        if estimator is not None:
            raise ValueError(
                f'estimator applies to "quantile" and "pvalue", not {type(self).__name__.lower()!r}'
            )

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
    def __init__(self, levels: FloatArray, estimator: Any):
        self.levels, self.given = levels, estimator is not None
        # the learners are built here, so that an estimator that cannot build them
        # fails before the statistic is evaluated
        self.models = [_quantile_learner(estimator, float(level)) for level in levels]

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Quantile":
        target = _finite_target(t)
        self.models = [_seeded(model, rng).fit(theta, target) for model in self.models]
        if self.given:
            _check_quantiles(self.models, self.levels, theta, t, target)
        return self

    def check_levels(self, levels: FloatArray) -> None:
        missing = levels[~np.isin(levels, self.levels)]
        if missing.size:
            fitted = ", ".join(f"{value:g}" for value in self.levels)
            raise ValueError(
                f"level {missing[0]:g} was not fitted; this calibrator has levels {fitted}"
            )

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        self.check_levels(levels)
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
                stacklevel=user_stacklevel(),
            )
            values = np.sort(values, axis=1)
        return values[:, np.searchsorted(self.levels, levels)]

    def pvalues(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        raise TypeError(QUANTILE_PVALUES)


def _check_quantiles(
    models: list[Any], levels: FloatArray, theta: FloatArray, t: FloatArray, target: FloatArray
) -> None:
    fitted = []
    for model, level in zip(models, levels, strict=True):
        values = np.asarray(model.predict(theta), np.float64).reshape(len(target))
        if np.isnan(values).any():
            raise ValueError(f"the estimator for level {level:g} predicts NaN on the calibration θ")
        fitted.append(values)
    tie = _TIE * np.max(np.abs(target))
    # infinite statistics, clipped to one value, and atoms at the fit are ties
    brackets = []
    for values in fitted:
        ties = ~np.isfinite(t) | (np.abs(target - values) <= tie)
        above = target > values
        brackets.append((np.mean(above & ~ties), np.mean(above | ties)))
    slack = _DEVIATIONS * np.sqrt(levels * (1 - levels) / len(target))
    missed = []
    for (lower, upper), level, deviation in zip(brackets, levels, slack, strict=True):
        alpha = float(miscoverage(level))
        odds = alpha / (1 - alpha)
        low, high = odds / _ODDS_FACTOR, odds * _ODDS_FACTOR
        if upper < low / (1 + low) - deviation:
            missed.append(f"{upper:.1%} at level {level:g} (α = {alpha:.1%})")
        elif lower > high / (1 + high) + deviation:
            missed.append(f"{lower:.1%} at level {level:g} (α = {alpha:.1%})")
    # one fit serves two levels only where both α lie in its bracket, as at an atom
    same = [
        f"{levels[i]:g} and {levels[j]:g}"
        for i in range(len(levels))
        for j in range(i + 1, len(levels))
        if np.array_equal(fitted[i], fitted[j])
        and not all(
            brackets[i][0] - slack[k] <= miscoverage(levels[k]) <= brackets[i][1] + slack[k]
            for k in (i, j)
        )
    ]
    if missed or same:
        found = []
        if missed:
            found.append(f"leaves {', '.join(missed)} of the calibration statistics above its fit")
        if same:
            found.append(f"fits the same values at levels {', '.join(same)}")
        warnings.warn(
            f"the estimator {'; it '.join(found)}; check that it minimizes the pinball loss "
            "at the level it is given",
            CalibrationWarning,
            stacklevel=user_stacklevel(),
        )


def _quantile_learner(estimator: Any, level: float) -> Any:
    if estimator is None:
        return HistGradientBoostingRegressor(loss="quantile", quantile=level, **_BOOSTING)
    expected = 'estimator for "quantile" must be a callable level -> unfitted regressor'
    if not callable(estimator):
        raise TypeError(f"{expected}, got {type(estimator).__name__}")
    try:
        model = estimator(level)
    except Exception as error:
        raise TypeError(f"{expected}; calling it with level {level:g} failed") from error
    if not hasattr(model, "fit"):
        raise TypeError(f"{expected}; it returned {type(model).__name__}, which has no fit")
    return model


def _cloned(estimator: Any) -> Any:
    # scikit-learn's clone refuses a class and an object without get_params, which
    # would otherwise fail only in fit, after the statistic is evaluated
    try:
        return clone(estimator)
    except TypeError as error:
        name = estimator.__name__ if isinstance(estimator, type) else type(estimator).__name__
        raise TypeError(
            'estimator for "pvalue" must be an unfitted scikit-learn-compatible classifier '
            f"instance, got {name}"
        ) from error


class PValue(_Method):
    def __init__(self, levels: FloatArray, estimator: Any):
        self.estimator = None if estimator is None else _cloned(estimator)

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "PValue":
        cutoffs = augment(theta, t, rng)
        features = np.column_stack([t[cutoffs].ravel(), np.repeat(theta, _CUTOFFS, axis=0)])
        labels = (t[:, None] >= t[cutoffs]).ravel().astype(np.int64)
        if self.estimator is None:
            # Ĝ(τ ∣ θ) = P(T ≥ τ ∣ θ) is non-increasing in τ, the first feature
            model = HistGradientBoostingClassifier(
                monotonic_cst=[-1] + [0] * theta.shape[1], **_BOOSTING
            )
        else:
            model = clone(self.estimator)
        self.model = _seeded(model, rng).fit(features, labels)
        self.column = int(np.flatnonzero(np.asarray(self.model.classes_) == 1)[0])
        finite = t[np.isfinite(t)]
        self.range = (float(finite.min()), float(finite.max()))
        # the default learner is monotone by its constraint
        self.checked = None
        if self.estimator is not None:
            self._check_monotone(features)
            self.checked = np.quantile(finite, np.linspace(0, 1, _CHECKS))
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        if self.checked is not None:
            _refuse_increasing(self._survival, self.checked, theta)
        # c = inf{t : Ĝ(t ∣ θ) ≤ α}, by bisection over the calibration statistics' range,
        # all levels at once: Ĝ is non-increasing, so {Ĝ > α} is the values up to c
        alpha = np.tile(miscoverage(levels), len(theta))
        repeated = np.repeat(theta, len(levels), axis=0)
        below, above = np.full(len(alpha), self.range[0]), np.full(len(alpha), self.range[1])
        for _ in range(_BISECTIONS):
            middle = (below + above) / 2
            accepted = self._survival(middle, repeated) > alpha
            below = np.where(accepted, middle, below)
            above = np.where(accepted, above, middle)
        # beyond the range Ĝ is extrapolated; where even the largest value is accepted, so
        # is every value
        values = np.where(self._survival(above, repeated) > alpha, np.inf, below)
        return values.reshape(len(theta), len(levels))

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
        survival = self._survival(features[:, 0], features[:, 1:]).reshape(tau.shape)
        increasing = (np.diff(np.take_along_axis(survival, order, axis=1), axis=1) > 0).any(axis=1)
        if increasing.any():
            warnings.warn(
                f"the estimator's survival function increases in the cutoff at "
                f"{increasing.mean():.1%} of the calibration parameters; a classifier "
                "monotone in its first feature gives nested threshold sets",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )


def _refuse_increasing(survival_of: Any, checked: FloatArray, theta: FloatArray) -> None:
    # where Ĝ increases in τ, {t : Ĝ(t ∣ θ) > α} is not an interval of t, so no
    # cutoff describes the sets that the p-values give
    n = len(checked)
    survival = survival_of(np.tile(checked, len(theta)), np.repeat(theta, n, axis=0))
    if (np.diff(survival.reshape(len(theta), n), axis=1) > 0).any():
        raise ValueError(
            "the estimator's survival function increases in the cutoff at one of the "
            "values of theta, where the sets are not threshold sets in the statistic "
            "and have no critical value; use pvalues or confidence_sets, or a classifier "
            "monotone in its first feature"
        )


class Conformal(_Method):
    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Conformal":
        self.sorted = np.sort(t)
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        return np.tile(_conformal_cutoffs(self.sorted, levels), (len(theta), 1))

    def pvalues(self, t: FloatArray, theta: FloatArray, *, strict: bool = False) -> FloatArray:
        return _conformal_pvalues(self.sorted, t, strict)

    def neighborhoods(self, p: int) -> int:
        return 1


class Partition(_Method):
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
            min_samples_leaf=self.min_cell_size, random_state=_seed(rng)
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


METHODS: dict[str, type[_Method]] = {
    "quantile": Quantile,
    "pvalue": PValue,
    "conformal": Conformal,
    "partition": Partition,
}


def augment(theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> np.ndarray:
    # the index of each pair's five cutoffs, (n, 5): the statistics of pairs among the 50
    # nearest neighbors of θᵢ, standardized per coordinate, never pair i itself and never
    # an infinite statistic (spec §7.3, S13)
    candidates = np.flatnonzero(np.isfinite(t))
    if len(candidates) < 2:
        raise ValueError("calibration needs at least two finite statistics for p-values")
    z = StandardScaler().fit_transform(theta)
    k = min(_NEIGHBORS + 1, len(candidates))
    index = NearestNeighbors(n_neighbors=k).fit(z[candidates])
    neighbors = candidates[index.kneighbors(z, return_distance=False)]
    # drop pair i where it is among its own neighbors, else the farthest neighbor
    own = neighbors == np.arange(len(t))[:, None]
    own[~own.any(axis=1), -1] = True
    neighbors = neighbors[~own].reshape(len(t), k - 1)
    picks = rng.integers(0, k - 1, size=(len(t), _CUTOFFS))
    return np.take_along_axis(neighbors, picks, axis=1)


def _conformal_cutoffs(sorted_t: FloatArray, levels: FloatArray) -> FloatArray:
    # the ⌈(n + 1)(1 − α)⌉-th smallest statistic, +inf past n (spec §7.4); rounding the
    # product removes its representation error (75 · 0.68 = 51.00000000000001)
    n = len(sorted_t)
    ranks = np.ceil(np.round((n + 1) * levels, 9)).astype(np.intp)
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


def _finite_target(t: FloatArray) -> FloatArray:
    # an infinite tᵢ becomes the largest finite statistic plus one: it still exceeds every
    # cutoff the regression could place among the finite values (spec §4)
    finite = np.isfinite(t)
    if not finite.any():
        raise ValueError("calibration needs at least one finite statistic")
    return np.where(finite, t, t[finite].max() + 1)


def _seeded(model: Any, rng: np.random.Generator) -> Any:
    # every random_state a learner leaves None, its nested learners' included, draws a
    # seed from the calibrator's rng, so that one rng reproduces the fit (spec §7.6);
    # CatBoost leaves an unset random_state out of get_params, so a constructor argument
    # missing from them counts as None, unless its synonym random_seed is set
    if not hasattr(model, "get_params"):
        return model
    params = model.get_params(deep=True)
    nested = {f"{key}__": value for key, value in params.items() if hasattr(value, "get_params")}
    for prefix, estimator in {"": model, **nested}.items():
        if (
            "random_state" in inspect.signature(type(estimator)).parameters
            and f"{prefix}random_seed" not in params
        ):
            params.setdefault(f"{prefix}random_state", None)
    unseeded = [
        key
        for key, value in params.items()
        if value is None and (key == "random_state" or key.endswith("__random_state"))
    ]
    return model.set_params(**{key: _seed(rng) for key in unseeded}) if unseeded else model


def _seed(rng: np.random.Generator) -> int:
    # scikit-learn takes an integer seed; drawing it from rng keeps one source of randomness
    return int(rng.integers(2**31 - 1))
