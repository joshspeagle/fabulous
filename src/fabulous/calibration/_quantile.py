import warnings
from typing import Any

import numpy as np
from scipy import stats

from fabulous._arrays import BoolArray, FloatArray, miscoverage, user_stacklevel
from fabulous.calibration._base import AtLevels, cloned, seeded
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
# a fitted value within 10⁻⁹ of a statistic, relative to their size, is a tie: about 10⁷
# float64 epsilons, room for a learner's rounding, and far below any gap a statistic
# resolves
_TIE = 1e-9


class Quantile(AtLevels):
    name = "quantile"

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
        self.models = [seeded(model, rng).fit(theta, target) for model in self.models]
        if self.given:
            _check_quantiles(self.models, self.levels, theta, finite, target)
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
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
