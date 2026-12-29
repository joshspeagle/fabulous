import inspect
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
from sklearn.base import clone

from fabulous._arrays import FloatArray

# bisection steps for a critical value: they close the interval searched, about the range of
# the statistic, to 2⁻⁶⁰ of its width, below float64 resolution
BISECTIONS = 60

QUANTILE_PVALUES = (
    'a "quantile" or "quantile_conformal" calibrator gives critical values at its fitted '
    "levels, not p-values; "
    'use method="pvalue", "marginal_conformal" or "partition" for p-values'
)
SPAN = "the finite calibration statistics span more than float64 can hold; rescale the statistic"


class Method(ABC):
    # one method's calibration; the constructor validates the method's own options
    name: ClassVar[str]
    # whether the statistic is discrete, so that values equal up to rounding are one value
    discrete = False

    def __init__(self, levels: FloatArray, estimator: Any):
        if estimator is not None:
            raise ValueError(
                'estimator applies to "quantile", "quantile_conformal" and "pvalue", not '
                f"{self.name!r}"
            )

    @abstractmethod
    def fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Method": ...

    @abstractmethod
    def critical_values(self, theta: FloatArray, levels: FloatArray) -> FloatArray: ...

    # p̂ of t (..., N) at θ (N, p), of t's shape. What depends on θ alone is computed once
    # for all the leading axes, and the caller bounds the size of t, so of the temporary
    # arrays. u, of t's shape, are the uniform draws of a smoothed conformal p-value (spec
    # §7.2), given only to the methods that have one
    @abstractmethod
    def pvalues(
        self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None
    ) -> FloatArray: ...

    # the number of neighborhoods the budget warning divides n by (spec §7.7)
    def neighborhoods(self, p: int) -> int:
        return int(10**p)


class AtLevels(Method):
    # a method that gives critical values at the levels it was fitted at, not p-values
    levels: FloatArray

    def discrete_cutoffs(
        self, cutoffs: FloatArray, below: FloatArray, value: FloatArray, edge: FloatArray
    ) -> FloatArray:
        # a cutoff c of a discrete statistic, given b, the smallest of its values λ(xᵢ; θ) over
        # the distinct calibration observations whose edge is at least c (inf if none), and a,
        # the next lower one (−inf if none), moves to the edge of b: the cutoffs a
        # non-randomized test can use (spec §7.2). A finite c above every finite value stays,
        # since infinity lies outside it
        return np.where(np.isposinf(value), cutoffs, edge)

    def pvalues(self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None) -> FloatArray:
        raise TypeError(QUANTILE_PVALUES)


def typical_size(t: FloatArray) -> float:
    # the median size of the distinct finite nonzero statistics, so that no share of the
    # pairs at 0 or at one large value sets it; 0 where there is none
    size = np.unique(np.abs(t[np.isfinite(t) & (t != 0)]))
    return float(np.median(size)) if len(size) else 0.0


def cloned(estimator: Any, method: str, kind: str) -> Any:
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


def seeded(model: Any, rng: np.random.Generator) -> Any:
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
    return model.set_params(**{key: seed(rng) for key in unseeded}) if unseeded else model


def seed(rng: np.random.Generator) -> int:
    # scikit-learn takes an integer seed; drawing it from rng keeps one source of randomness
    return int(rng.integers(2**31 - 1))
