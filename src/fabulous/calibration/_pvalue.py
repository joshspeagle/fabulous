import inspect
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.utils import gen_batches

from fabulous._arrays import BoolArray, FloatArray, miscoverage, user_stacklevel
from fabulous.calibration._base import BISECTIONS, Method, cloned, seeded
from fabulous.calibration._networks import NeuralMonotone
from fabulous.warnings import CalibrationWarning

# "pvalue" draws each pair's cutoffs among its 50 nearest neighbors in θ (spec S13), five
# per pair (S7)
_NEIGHBORS = 50
_CUTOFFS = 5

# rows of (θ, level) that the bisection of "pvalue" holds at once: for NeuralMonotone's
# default 16 knots, about 2¹⁶ rows × 8 B × (18 outputs + 16 softplus terms + 4 temporary
# arrays of 16 terms in z) = 51 MB
_BISECTED_ROWS = 2**16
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
        for _ in range(BISECTIONS):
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
