import warnings
from typing import Any

import numpy as np
from scipy import special
from sklearn.base import clone

from fabulous._arrays import FloatArray, miscoverage, user_stacklevel
from fabulous.calibration._base import SPAN, AtLevels, cloned, seeded
from fabulous.calibration._networks import NeuralQuantile
from fabulous.warnings import CalibrationWarning

# a quantile learner of level 1 − α leaves at most α of its training statistics strictly
# above its fit and at least α at or above it (the pinball loss's first-order
# condition); the check warns when that bracket misses the band whose odds are within a
# factor of 2 of α's, widened by 4 times √(α(1 − α)/n), the scale at which n pairs
# resolve a quantile, for regularized fits; it catches the wrong loss or level, and a
# fit far off where n · α is small (DECISIONS #49)
_ODDS_FACTOR = 2.0
_DEVIATIONS = 4.0
# the rounding of a learner whose labels or predictions are float32, relative to 1 plus the
# size of the score: 4 units of roundoff of float32
_ROUNDING = 4 * float(np.finfo(np.float32).eps)


class NormalScores:
    # g(t) = Φ⁻¹(F̂(t)) with F̂(a) = (#{tᵢ < a} + ½ #{tᵢ = a})/n, linear between the distinct
    # values (spec §7.6). Beyond the largest value g follows the line from the median to it, so
    # that g increases strictly from the smallest value on, and g⁻¹ maps the quantiles of g(T)
    # to those of T. Below the smallest value g is constant and g⁻¹ gives that value
    def __init__(self, t: FloatArray):
        self.values, counts = np.unique(t, return_counts=True)
        self.scores = special.ndtri((np.cumsum(counts) - counts / 2) / len(t))
        top = self.values[-1]
        if not np.isfinite(top - self.values[0]):
            raise ValueError(SPAN)
        # a constant statistic has the one score 0 and no line, and one whose values differ
        # by a few units of roundoff may have a rise of 0
        rise = top - np.interp(0, self.scores, self.values)
        self.slope = float(rise / (self.scores[-1] or 1.0)) or abs(float(top)) or 1.0

    def forward(self, t: FloatArray) -> FloatArray:
        beyond = np.maximum(t - self.values[-1], 0)
        return np.asarray(np.interp(t, self.values, self.scores) + beyond / self.slope)

    def inverse(self, z: FloatArray) -> FloatArray:
        beyond = np.maximum(z - self.scores[-1], 0)
        return np.asarray(np.interp(z, self.scores, self.values) + beyond * self.slope)

    def rounded(self, z: FloatArray) -> FloatArray:
        # z, or the nearest score of a value where z is within a learner's rounding of it: a
        # cutoff a few units of roundoff below an atom would reject the atom (#103)
        middles = (self.scores[1:] + self.scores[:-1]) / 2
        nearest = self.scores[np.searchsorted(middles, z)]
        return np.where(np.abs(z - nearest) <= _ROUNDING * (1 + np.abs(nearest)), nearest, z)


def pinball_loss(t: FloatArray, cutoffs: FloatArray, levels: FloatArray) -> float:
    # the mean over the pairs and levels of ρ_{1−α}(g(tᵢ) − g(cᵢ)), for t (n,) and cutoffs
    # (n, k), with g the normal scores of these t, so that it is one scale for every calibrator
    # compared on them, whatever it was fitted to. An infinite value counts as the learners fit
    # it, as the largest finite score plus one
    finite = t[np.isfinite(t)]
    if not finite.size:
        raise ValueError("score needs at least one finite statistic")
    normal = NormalScores(finite)
    top = normal.scores[-1] + 1
    error = np.minimum(normal.forward(t), top)[:, None] - np.minimum(normal.forward(cutoffs), top)
    return float(np.maximum(levels * error, (levels - 1) * error).mean())


class Quantile(AtLevels):
    name = "quantile"

    def __init__(self, levels: FloatArray, estimator: Any):
        self.levels, self.given = levels, estimator is not None
        # the learners are built here, so that an estimator that cannot build them
        # fails before the statistic is evaluated
        self.models = [_quantile_learner(estimator, float(level)) for level in levels]

    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Quantile":
        finite = np.isfinite(t)
        if not finite.any():
            raise ValueError("calibration needs at least one finite statistic")
        self.map = NormalScores(t[finite])
        # the learners fit an infinite statistic as the largest finite score plus one, and a
        # fit at least halfway from the one to the other is an infinite cutoff (spec §7.2). A
        # fit at the largest finite score is finite, since that value can have probability
        # above α
        largest = self.map.scores[-1]
        target = np.minimum(self.map.forward(t), largest + 1)
        self.models = [seeded(model, rng).fit(theta, target) for model in self.models]
        self.stand_in, self.threshold, self.infinite = np.inf, np.inf, []
        if not finite.all():
            self.stand_in, self.threshold = largest + 1, largest + 0.5
            # where P(Λ = ∞ ∣ θ) passes through α, the fit above can cross from the finite
            # scores to the stand-in too late. The 1 − α quantile of 1{Λ = ∞} is 1 exactly
            # where that probability exceeds α
            self.infinite = [clone(model).fit(theta, 1.0 - finite) for model in self.models]
        if self.given:
            fitted = self.predict_target(theta).T
            _check_quantiles(
                np.where(fitted >= self.threshold, self.stand_in, fitted), self.levels, target
            )
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        target = self.predict_target(theta)
        values = np.where(target >= self.threshold, np.inf, self.map.inverse(target))
        # rearrangement (Chernozhukov, Fernández-Val & Galichon 2010): sorting across the
        # fitted levels makes the cutoffs monotone in the level at each θ (fixes D-25)
        crossed = (values[:, 1:] < values[:, :-1]).any(axis=1)
        if crossed.any():
            warnings.warn(
                f"the quantile estimates crossed at {crossed.mean():.1%} of the parameter "
                "values and were rearranged; a larger calibration set reduces crossing",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
            values = np.sort(values, axis=1)
        return values[:, np.searchsorted(self.levels, levels)]

    def predict_target(self, theta: FloatArray) -> FloatArray:
        # the fitted quantiles of the normal scores at every fitted level, (m, k), where an
        # infinite cutoff is at least the threshold
        fitted = self.map.rounded(_predictions(self.models, theta))
        if self.infinite:
            infinite = _predictions(self.infinite, theta) >= 0.5
            fitted = np.where(infinite, np.maximum(fitted, self.stand_in), fitted)
        return fitted


def _predictions(models: list[Any], theta: FloatArray) -> FloatArray:
    return np.column_stack([np.asarray(model.predict(theta), np.float64) for model in models])


def _check_quantiles(fitted: FloatArray, levels: FloatArray, target: FloatArray) -> None:
    nan = np.isnan(fitted).any(axis=1)
    if nan.any():
        raise ValueError(f"the estimator for level {levels[nan][0]:g} predicts NaN on the θ")
    # a fit at an atom, or an infinite one, equals the score of its ties
    lower, upper = np.mean(target > fitted, axis=1), np.mean(target >= fitted, axis=1)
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
        else cloned(estimator, '"quantile" and "quantile_conformal"', "regressor")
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
