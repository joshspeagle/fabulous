import inspect
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import gen_batches

from fabulous._arrays import BoolArray, FloatArray, miscoverage, user_stacklevel
from fabulous.calibration.backends import NeuralMonotone, NeuralQuantile
from fabulous.warnings import CalibrationWarning

# "pvalue" draws each pair's cutoffs among its 50 nearest neighbors in θ (spec S13), five
# per pair (S7)
_NEIGHBORS = 50
_CUTOFFS = 5
# bisection steps for a critical value of "pvalue": 2⁻⁶⁰ of the range of the statistic,
# below float64 resolution
_BISECTIONS = 60
# "quantile_conformal" fits on all but one of 5 folds: CV+ with K = 5, as in the
# experiment that compared it (notes/experiments/2026-12-07-crossfit-cqr); its coverage
# bound 1 − 2α − √(2/n) does not depend on K (Barber et al. 2021, Theorem 4)
_FOLDS = 5
# rows of (θ, level) that the bisection of "pvalue" holds at once: for NeuralMonotone's
# default 16 knots, about 2¹⁶ rows × 8 B × (18 outputs + 16 softplus terms + 4 temporary
# arrays of 16 terms in z) = 51 MB
_BISECTED_ROWS = 2**16
# points at which critical_values checks a given estimator's Ĝ for increases over the
# bisection's range: as many as the bisection's steps, so the check at most doubles its cost
_CHECKS = 60
# a quantile learner of level 1 − α leaves at most α of its training statistics strictly
# above its fit and at least α at or above it (the pinball loss's first-order
# condition); the check warns when that bracket misses the band whose odds are within a
# factor of 2 of α's, widened by 4 times √(α(1 − α)/n), the scale at which n pairs
# resolve a quantile, for regularized fits; it catches the wrong loss or level, and a
# fit far off where n · α is small (DECISIONS #49)
_ODDS_FACTOR = 2.0
_DEVIATIONS = 4.0
# a fitted value within 10⁻⁹ of a statistic, relative to their size, is a tie: about 10⁷
# float64 epsilons, room for a learner's rounding, and far below any gap a statistic
# resolves
_TIE = 1e-9


QUANTILE_PVALUES = (
    'a "quantile" or "quantile_conformal" calibrator gives critical values at its fitted '
    "levels, not p-values; "
    'use method="pvalue", "marginal_conformal" or "partition" for p-values'
)


class _Method(ABC):
    # one method's calibration; the constructor validates the method's own options
    def __init__(self, levels: FloatArray, estimator: Any):
        if estimator is not None:
            raise ValueError(
                'estimator applies to "quantile", "quantile_conformal" and "pvalue", not '
                f"{next(name for name, kind in METHODS.items() if kind is type(self))!r}"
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


class AtLevels(_Method):
    # a method that gives critical values at the levels it was fitted at, not p-values
    levels: FloatArray

    def check_levels(self, levels: FloatArray) -> None:
        missing = levels[~np.isin(levels, self.levels)]
        if missing.size:
            fitted = ", ".join(f"{value:g}" for value in self.levels)
            raise ValueError(
                f"level {missing[0]:g} was not fitted; this calibrator has levels {fitted}"
            )

    def discrete_cutoffs(
        self, cutoffs: FloatArray, below: FloatArray, above: FloatArray
    ) -> FloatArray:
        # a cutoff c of a discrete statistic, given a, the largest of its values λ(xᵢ; θ)
        # over the distinct calibration observations below c (−inf if none), and b, the
        # smallest at least c (inf if none), moves up to b: the cutoffs a non-randomized
        # test can use (spec §7.2)
        return above

    def pvalues(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        raise TypeError(QUANTILE_PVALUES)


class Quantile(AtLevels):
    def __init__(self, levels: FloatArray, estimator: Any):
        self.levels, self.given = levels, estimator is not None
        # the learners are built here, so that an estimator that cannot build them
        # fails before the statistic is evaluated
        self.models = [_quantile_learner(estimator, float(level)) for level in levels]

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Quantile":
        # quantiles are equivariant under increasing affine maps, q_α(m + sT) = m + s q_α(T),
        # so the learners fit standardized statistics and the cutoffs are mapped back; a
        # learner's tolerances and float32 labels then do not depend on the scale (#101)
        finite = np.isfinite(t)
        if not finite.any():
            raise ValueError("calibration needs at least one finite statistic")
        self.center = float(np.median(t[finite]))
        self.spread = float(stats.iqr(t[finite]) or np.ptp(t[finite]) or abs(self.center) or 1.0)
        z = (t - self.center) / self.spread
        if not np.isfinite(z[finite]).all():
            # an interquartile range far below the range overflows the extremes
            self.spread = float(np.ptp(t[finite]))
            z = (t - self.center) / self.spread
            if not np.isfinite(z[finite]).all():
                raise ValueError(
                    "the finite calibration statistics span more than float64 can hold; "
                    "rescale the statistic"
                )
        # an infinite zᵢ becomes the largest finite one plus one: it still exceeds every
        # cutoff the regression could place among the finite values (spec §4)
        target = np.where(finite, z, z[finite].max() + 1)
        self.models = [_seeded(model, rng).fit(theta, target) for model in self.models]
        if self.given:
            _check_quantiles(self.models, self.levels, theta, finite, target)
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        self.check_levels(levels)
        values = self.predict(theta)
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

    def predict(self, theta: FloatArray) -> FloatArray:
        # the fitted quantiles at every fitted level, (m, k), mapped back to the
        # statistic's scale
        values = np.column_stack([model.predict(theta) for model in self.models])
        scaled = self.spread * np.asarray(values, np.float64)
        # m + s·((a − m)/s) can round a few ulps below a: a cutoff fitted exactly at an
        # atom a would then reject it, so the cutoffs are raised by a bound on that error,
        # 8 units of roundoff of the larger term (#103)
        error = 4 * np.finfo(np.float64).eps * (abs(self.center) + np.abs(scaled))
        return np.asarray(self.center + scaled + error, np.float64)


def _check_quantiles(
    models: list[Any],
    levels: FloatArray,
    theta: FloatArray,
    finite: BoolArray,
    target: FloatArray,
) -> None:
    fitted = np.stack(
        [np.asarray(model.predict(theta), np.float64).reshape(len(target)) for model in models]
    )
    nan = np.isnan(fitted).any(axis=1)
    if nan.any():
        raise ValueError(f"the estimator for level {levels[nan][0]:g} predicts NaN on the θ")
    # ties: atoms at the fit, and infinite statistics where the fit reaches their clipped
    # value, above every finite statistic
    # the tolerance is relative to each pair's own size, floored at the standardized
    # statistics' median size for atoms at the median, which standardizing maps to 0, so
    # that one large statistic does not widen it elsewhere
    floor = max(float(np.median(np.abs(target))), np.finfo(np.float64).tiny)
    size = np.maximum(np.maximum(np.abs(target), np.abs(fitted)), floor)
    ties = (np.abs(target - fitted) <= _TIE * size) | (~finite & (fitted >= target[finite].max()))
    above = target > fitted
    lower, upper = np.mean(above & ~ties, axis=1), np.mean(above | ties, axis=1)
    alpha = miscoverage(levels)
    slack = _DEVIATIONS * np.sqrt(alpha * (1 - alpha) / len(target))
    low = alpha / (alpha + _ODDS_FACTOR * (1 - alpha)) - slack
    high = _ODDS_FACTOR * alpha / (_ODDS_FACTOR * alpha + 1 - alpha) + slack
    share = np.where(upper < low, upper, lower)
    missed = np.flatnonzero((upper < low) | (lower > high))
    found = [
        f"leaves {share[i]:.1%} of the calibration statistics above its fit at level "
        f"{levels[i]:g}, where α is {alpha[i]:.1%}"
        for i in missed
    ]
    # one fit serves several levels only where every α lies in its bracket, as at an atom
    _, group = np.unique(fitted + 0.0, axis=0, return_inverse=True)
    for g in np.unique(group):
        shared = group.ravel() == g
        first = np.flatnonzero(shared)[0]
        holds = (lower[first] - slack <= alpha) & (alpha <= upper[first] + slack)
        if shared.sum() > 1 and not holds[shared].all():
            found.append(
                f"fits the same values at levels {', '.join(f'{v:g}' for v in levels[shared])}"
            )
    if found:
        warnings.warn(
            f"the estimator {'; it '.join(found)}; check that it minimizes the pinball loss "
            "at the level it is given, and that the budget leaves enough pairs beyond it",
            CalibrationWarning,
            stacklevel=user_stacklevel(),
        )


def _quantile_learner(estimator: Any, level: float) -> Any:
    # a copy of the one regressor given, with its level set where its library keeps it,
    # on it or on the one learner nested in it, as in a pipeline (DECISIONS #78)
    model = (
        NeuralQuantile()
        if estimator is None
        else _cloned(estimator, '"quantile" and "quantile_conformal"', "regressor")
    )
    params = model.get_params(deep=True)
    prefixes = [""] + [f"{key}__" for key, value in params.items() if hasattr(value, "get_params")]
    found = [setting for prefix in prefixes if (setting := _level_setting(params, prefix, level))]
    if len(found) != 1:
        raise TypeError(
            'estimator for "quantile" and "quantile_conformal" must be a quantile regressor, '
            "or hold exactly one, whose level the calibrator can set: a parameter quantile, "
            "as NeuralQuantile, HistGradientBoostingRegressor and QuantileRegressor have; "
            'alpha with loss="quantile" or objective="quantile", as in '
            "GradientBoostingRegressor and LightGBM; or CatBoost's loss_function or objective "
            '"Quantile"; with a loss, objective or strategy, it must be the quantile one; got '
            f"{type(model).__name__}" + (", which holds several" if found else "")
        )
    return model.set_params(**found[0])


def _level_setting(params: dict[str, Any], prefix: str, level: float) -> dict[str, Any] | None:
    # the parameter that sets the level of the learner at prefix, if it fits a quantile:
    # CatBoost's loss string; quantile, unless a loss, objective or strategy says
    # otherwise (QuantileRegressor's alpha is its penalty, so quantile comes first); alpha
    # beside a quantile loss or objective
    own = {key[len(prefix) :]: value for key, value in params.items() if key.startswith(prefix)}
    own = {key: value for key, value in own.items() if "__" not in key}
    for key in ("loss_function", "objective"):
        if str(own.get(key)).startswith("Quantile"):
            return {f"{prefix}{key}": f"Quantile:alpha={level!r}"}
    kinds = {own[key] for key in ("loss", "objective", "strategy") if key in own}
    if kinds - {"quantile"}:
        return None
    if "quantile" in own:
        return {f"{prefix}quantile": level}
    return {f"{prefix}alpha": level} if kinds else None


def _cloned(estimator: Any, method: str, kind: str) -> Any:
    # scikit-learn's clone refuses a class and an object without get_params, which
    # would otherwise fail only in fit, after the statistic is evaluated
    try:
        return clone(estimator)
    except TypeError as error:
        name = estimator.__name__ if isinstance(estimator, type) else type(estimator).__name__
        raise TypeError(
            f"estimator for {method} must be an unfitted scikit-learn-compatible {kind} "
            f"instance, got {name}"
        ) from error


class PValue(_Method):
    def __init__(self, levels: FloatArray, estimator: Any):
        self.estimator = None if estimator is None else _cloned(estimator, '"pvalue"', "classifier")

    def check_columns(self, columns: int) -> None:
        # scikit-learn places a monotone constraint by column and fails only at fit
        constraint = getattr(self.estimator, "monotonic_cst", None)
        if constraint is not None and not isinstance(constraint, dict):
            if len(constraint) != 1 + columns:
                raise ValueError(
                    f"the estimator's monotonic_cst has {len(constraint)} entries, but its "
                    f"features are the cutoff and {columns} calibration parameter columns; "
                    f"boosting_monotone({columns}) builds such a learner"
                )

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "PValue":
        cutoffs = augment(theta, t, rng)
        features = np.column_stack([t[cutoffs].ravel(), np.repeat(theta, _CUTOFFS, axis=0)])
        labels = (t[:, None] >= t[cutoffs]).ravel().astype(np.int64)
        model = NeuralMonotone() if self.estimator is None else clone(self.estimator)
        held = _held_pairs(model, len(t), rng)
        train = ~held
        validation = {}
        if held.any():
            if "early_stopping" in model.get_params():
                # stopping was decided on all rows; scikit-learn would decide "auto" again
                # on the training rows alone, and ignore X_val just above 10,000 of them
                model.set_params(early_stopping=True)
            validation = {"X_val": features[held], "y_val": labels[held]}
        self.model = _seeded(model, rng).fit(features[train], labels[train], **validation)
        self.column = int(np.flatnonzero(np.asarray(self.model.classes_) == 1)[0])
        finite = t[np.isfinite(t)]
        self.range = (float(finite.min()), float(finite.max()))
        # the default learner is monotone by construction
        self.checked = None
        if self.estimator is not None:
            self._check_monotone(features)
            self.checked = np.quantile(finite, np.linspace(0, 1, _CHECKS))
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        if self.checked is not None:
            _refuse_increasing(self._survival, self.checked, theta)
        # in blocks of θ, which bound the memory of the network's outputs at every row
        step = max(1, _BISECTED_ROWS // len(levels))
        return np.concatenate(
            [self._bisect(theta[rows], levels) for rows in gen_batches(len(theta), step)]
        )

    def _bisect(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        # c = inf{t : Ĝ(t ∣ θ) ≤ α}, by bisection over the calibration statistics' range,
        # all levels at once: Ĝ is non-increasing, so {Ĝ > α} is the values up to c
        alpha = np.tile(miscoverage(levels), len(theta))
        survival = self._curve(np.repeat(theta, len(levels), axis=0))
        below, above = np.full(len(alpha), self.range[0]), np.full(len(alpha), self.range[1])
        for _ in range(_BISECTIONS):
            middle = (below + above) / 2
            accepted = survival(middle) > alpha
            below = np.where(accepted, middle, below)
            above = np.where(accepted, above, middle)
        # beyond the range Ĝ is extrapolated; where even the largest value is accepted, so
        # is every value
        values = np.where(survival(above) > alpha, np.inf, below)
        return values.reshape(len(theta), len(levels))

    def discrete_cutoffs(
        self, cutoffs: FloatArray, below: FloatArray, above: FloatArray
    ) -> FloatArray:
        # the largest t whose read point (discrete_points) is below c, so that λ ≤ ĉ
        # accepts what p̂ > α accepts: b if b < 2c − a, else just below 2c − a; with
        # nothing below c, only the smallest value, whose p̂ is 1
        bound = 2 * cutoffs - below
        moved = np.where(above < bound, above, np.nextafter(bound, -np.inf))
        return np.where(np.isneginf(below), above, moved)

    def discrete_points(self, t: FloatArray, below: FloatArray) -> FloatArray:
        # G(· ∣ θ) jumps at each value of a discrete statistic, where a cutoff drawn at
        # another θ never lands, so the learner averages across the jump (issue #124);
        # G(t ∣ θ) = P(Λ ≥ t) is read halfway down to a, the next lower value, where G
        # is flat, farthest from both jumps; −inf where nothing is below, read as p = 1
        return np.where(np.isneginf(below), -np.inf, (t + below) / 2)

    def pvalues(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        # an infinite statistic rules θ out (spec §4): its p-value is 0
        infinite = np.isposinf(t)
        values = self._survival(np.where(infinite, self.range[1], t), theta)
        return np.where(infinite, 0.0, values)

    def _curve(self, theta: FloatArray) -> Callable[[FloatArray], FloatArray]:
        # Ĝ(· ∣ θ) at each row of θ as a function of the cutoffs; a NeuralMonotone
        # evaluates its θ layers once, for all the cutoffs of the bisection (#152); not a
        # subclass, whose predict_proba may differ
        if type(self.model) is NeuralMonotone:
            return self.model._survival_function(theta)
        return lambda t: self._survival(t, theta)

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


class QuantileConformal(AtLevels):
    # CV+ (Barber, Candès, Ramdas & Tibshirani 2021, Eq. 11, one-sided as in their
    # Appendix A): q̂₋ₖ is "quantile" fitted without fold k, sᵢ = tᵢ − q̂₋ₖ₍ᵢ₎(θᵢ), and
    # ĉ_α(θ) is the ⌈(1 − α)(n + 1)⌉-th smallest of q̂₋ₖ₍ᵢ₎(θ) + sᵢ over the n pairs.
    # The theorem takes folds of equal size n/K (their §3), so the n mod K pairs left
    # over join every fold's training set and are never scored: the scored pairs and a
    # new one are still exchangeable given them, and n becomes K⌊n/K⌋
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
        self.check_levels(levels)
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
    "quantile_conformal": QuantileConformal,
    "marginal_conformal": Conformal,
    "partition": Partition,
}


def _held_pairs(model: Any, n: int, rng: np.random.Generator) -> BoolArray:
    # gradient boosting early-stops on a random share of its rows, but a pair's rows
    # share its statistic, so a held-out row's siblings are in training and the stopping
    # rewards memorizing pairs; the same share of whole pairs is held out instead
    # (DECISIONS #58, notes/experiments/2026-12-06-pvalue-deficit)
    # the mask is over the rows, each pair's five together; a learner qualifies when its
    # fit takes X_val and it has a validation_fraction, and stops unless it says otherwise
    held = np.zeros(n, dtype=bool)
    params = model.get_params()
    if (
        "X_val" not in inspect.signature(model.fit).parameters
        or "validation_fraction" not in params
    ):
        return np.repeat(held, _CUTOFFS)
    share, stopping = params["validation_fraction"], params.get("early_stopping", True)
    if stopping == "auto":
        # scikit-learn's rule, on all the rows
        stopping = n * _CUTOFFS > 10_000
    if not stopping or share is None:
        return np.repeat(held, _CUTOFFS)
    # a float is a share of the rows, so of the pairs; an integer a number of rows
    count = int(np.ceil(share * n)) if isinstance(share, float) else -(-share // _CUTOFFS)
    held[rng.permutation(n)[: min(max(count, 1), n - 1)]] = True
    return np.repeat(held, _CUTOFFS)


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
    for _ in range(_BISECTIONS):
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


def _seeded(model: Any, rng: np.random.Generator) -> Any:
    # every random_state a learner leaves None, its nested learners' included, draws a
    # seed from the calibrator's random_state, so that one seed reproduces the fit (spec
    # §7.6);
    # CatBoost leaves an unset random_state out of get_params, so a constructor argument
    # missing from them counts as None, unless its synonym random_seed is set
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
