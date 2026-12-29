import inspect
import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from fabulous._arrays import BoolArray, FloatArray, blocks, miscoverage, user_stacklevel
from fabulous.calibration._base import BISECTIONS, SPAN, Method, cloned, seeded, typical_size
from fabulous.calibration._networks import NeuralMonotone
from fabulous.warnings import CalibrationWarning

# "pvalue" draws each pair's cutoffs among its 50 nearest neighbors in θ (spec S13), five
# per pair (S7)
_NEIGHBORS = 50
_CUTOFFS = 5

# points at which critical_values checks a given estimator's Ĝ for increases over the
# bisection's range: as many as the bisection's steps, so the check at most doubles its cost
_CHECKS = 60


class PValue(Method):
    name = "pvalue"

    def __init__(self, levels: FloatArray, estimator: Any):
        self.estimator = None if estimator is None else cloned(estimator, '"pvalue"', "classifier")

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
        finite = t[np.isfinite(t)]
        if len(finite) < 2:
            raise ValueError("calibration needs at least two finite statistics for p-values")
        low, high = self.range = (float(finite.min()), float(finite.max()))
        # where one large statistic makes the range about 2³⁰ times the typical size or more,
        # the bisection takes the steps that resolve 2⁻³⁰ of that size
        doublings = math.frexp(high - low)[1] - math.frexp(typical_size(finite))[1]
        self.steps = max(BISECTIONS, doublings + 1 + BISECTIONS // 2)
        self.infinite = len(finite) < len(t)
        if self.infinite:
            # an infinite statistic counts as a value of its own beyond the finite ones, by
            # their range, as a cutoff too, so that Ĝ there is fitted to the share of
            # infinite statistics (spec §7.3)
            stand_in = high + ((high - low) or abs(high) or 1.0)
            if not np.isfinite(stand_in):
                raise ValueError(SPAN)
            self.range = (low, stand_in)
            t = np.minimum(t, stand_in)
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
        self.model = seeded(model, rng).fit(features[train], labels[train], **validation)
        self.column = int(np.flatnonzero(np.asarray(self.model.classes_) == 1)[0])
        # the default learner is monotone by construction
        self.checked = None
        if self.estimator is not None:
            self._check_monotone(features)
            self.checked = np.quantile(t, np.linspace(0, 1, _CHECKS))
        return self

    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        if self.checked is not None:
            for rows in blocks(len(theta), _CHECKS):
                _refuse_increasing(self._survival, self.checked, theta[rows])
        return np.concatenate(
            [self._bisect(theta[rows], levels) for rows in blocks(len(theta), len(levels))]
        )

    def _bisect(self, theta: FloatArray, levels: FloatArray) -> FloatArray:
        # c = inf{t : Ĝ(t ∣ θ) ≤ α}, by bisection over the calibration statistics' range, up
        # to the stand-in for infinity if any is infinite, all levels at once: Ĝ is
        # non-increasing, so {Ĝ > α} is the values up to c
        alpha = np.tile(miscoverage(levels), len(theta))
        survival = self._curve(np.repeat(theta, len(levels), axis=0))
        below, above = np.full(len(alpha), self.range[0]), np.full(len(alpha), self.range[1])
        for _ in range(self.steps):
            middle = (below + above) / 2
            accepted = survival(middle) > alpha
            below = np.where(accepted, middle, below)
            above = np.where(accepted, above, middle)
        # above the range Ĝ keeps its value at the top; where the top is accepted, so is every
        # finite value, and infinity if it is the top
        values = np.where(survival(above) > alpha, np.inf, below)
        return values.reshape(len(theta), len(levels))

    def discrete_cutoffs(
        self, cutoffs: FloatArray, below: FloatArray, value: FloatArray, edge: FloatArray
    ) -> FloatArray:
        # the largest t whose read point (discrete_points) is below c, so that λ ≤ ĉ accepts
        # what p̂ > α accepts. Up to the edge of b, that point is (min(t, b) + a)/2, and past
        # it (t + b)/2. With nothing below c, p̂ is 1 at the smallest value, and Ĝ is read at t
        # itself where no value is finite
        bound = 2 * cutoffs - below
        at_value = np.maximum(edge, np.nextafter(2 * cutoffs - value, -np.inf))
        moved = np.where(value < bound, at_value, np.nextafter(bound, -np.inf))
        return np.where(np.isneginf(below) & np.isposinf(value), cutoffs, moved)

    def discrete_points(self, t: FloatArray, below: FloatArray, value: FloatArray) -> FloatArray:
        # G(· ∣ θ) jumps at each value of a discrete statistic, where a cutoff drawn at
        # another θ never lands, so the learner averages across the jump (issue #124);
        # G(t ∣ θ) = P(Λ ≥ t) is read halfway down to a, the next lower value, where G
        # is flat, farthest from both jumps; −inf where nothing is below, read as p = 1. A t
        # above b by rounding alone is read as b. Infinity, a value at every θ, is read at
        # itself, as is every t where the statistic has no finite value
        with np.errstate(invalid="ignore"):
            points = (np.minimum(t, value) + below) / 2
        return np.where(np.isneginf(below) & np.isposinf(value), t, points)

    def pvalues(self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None) -> FloatArray:
        # above the range Ĝ keeps its value at the top, as in _bisect. The top is infinity, or
        # else no calibration statistic is infinite, and its p-value is 0. −inf stands for a
        # value with none below it (discrete_points), whose p-value is 1
        lowest = np.isneginf(t)
        values = self._curve(theta)(np.where(lowest, self.range[1], np.minimum(t, self.range[1])))
        if not self.infinite:
            values = np.where(np.isposinf(t), 0.0, values)
        return np.where(lowest, 1.0, values)

    def _curve(self, theta: FloatArray) -> Callable[[FloatArray], FloatArray]:
        # Ĝ(· ∣ θ) at each row of θ (N, p) as a function of the cutoffs (..., N); a
        # NeuralMonotone evaluates its θ layers once, for all the cutoffs (#152, #194); not
        # a subclass, whose predict_proba may differ
        if type(self.model) is NeuralMonotone:
            return self.model._survival_function(theta)
        return lambda t: self._survival(t, theta)

    def _survival(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        # a classifier takes one row of features for each pair of t (..., N) and θ (N, p)
        pairs = np.tile(theta, (t.size // len(theta), 1))
        probability = self.model.predict_proba(np.column_stack([t.ravel(), pairs]))
        return np.asarray(probability[:, self.column], np.float64).reshape(t.shape)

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
    survival = survival_of(np.tile(checked[:, None], len(theta)), theta)
    if (np.diff(survival, axis=0) > 0).any():
        raise ValueError(
            "the estimator's survival function increases in the cutoff at one of the "
            "values of theta, where the sets are not threshold sets in the statistic "
            "and have no critical value; use pvalues or confidence_sets, or a classifier "
            "monotone in its first feature"
        )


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
    # nearest neighbors of θᵢ, standardized per coordinate, never pair i itself (spec §7.3,
    # S13)
    z = StandardScaler().fit_transform(theta)
    k = min(_NEIGHBORS + 1, len(t))
    neighbors = NearestNeighbors(n_neighbors=k).fit(z).kneighbors(z, return_distance=False)
    # drop pair i where it is among its own neighbors, else the farthest neighbor
    own = neighbors == np.arange(len(t))[:, None]
    own[~own.any(axis=1), -1] = True
    neighbors = neighbors[~own].reshape(len(t), k - 1)
    picks = rng.integers(0, k - 1, size=(len(t), _CUTOFFS))
    return np.take_along_axis(neighbors, picks, axis=1)
