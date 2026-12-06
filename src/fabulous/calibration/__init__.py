"""Calibration of a test statistic's critical values or p-values as functions of θ."""

import warnings
from typing import Any, cast

import numpy as np
from sklearn.neighbors import NearestNeighbors

from fabulous._arrays import (
    FloatArray,
    as_float64,
    as_levels,
    as_observations,
    as_parameters,
    as_rng,
    check_paired,
    from_package,
    import_torch,
    row_hashes,
)
from fabulous.calibration import _methods
from fabulous.statistics import Statistic, _no_nan
from fabulous.warnings import CalibrationWarning

__all__ = ["Calibrator"]

_METHODS = ("auto", "pvalue", "quantile", "conformal", "partition")
# the budget warning fires below 20 calibration points beyond the cutoff per neighborhood
# (spec §7.7, S9), at α = 0.05 when no level is given
_BEYOND_CUTOFF = 20
_DEFAULT_LEVEL = 0.95
# The extrapolation warning (spec §7.1, DECISIONS #23): where the calibration θ are
# locally uniform, a point's distance D to the nearest of them has P(D > d) =
# exp(−c dᵖ), the same law for a calibration point and for any other point (Slivnyak's
# theorem), so 1% of points inside the proposal lie beyond the 99th percentile d₉₉ of
# the calibration set's own distances. The threshold d₉₉ · (ln 10⁹ / ln 100)^(1/p) is
# exceeded there with probability 10⁻⁹, and a hole of a few spacings still exceeds it.
_EXTRAPOLATION_QUANTILE = 0.99
_FALSE_ALARM = 1e-9


class Calibrator:
    """Critical values ĉ_α(θ) or p-values p̂(x; θ) of a statistic, calibrated at every θ.

    Fitted on calibration pairs (θᵢ, xᵢ) with θᵢ drawn from a proposal r(θ) and xᵢ
    simulated at θᵢ. Each method estimates the law of Λ_θ = λ(X; θ) as a function of θ:

    - ``"quantile"``: quantile regression of tᵢ = λ(xᵢ; θᵢ) on θᵢ at each level 1 − α,
      ĉ_α(θ) = inf{t : P(Λ_θ ≤ t) ≥ 1 − α};
    - ``"pvalue"``: a classifier, monotone in the cutoff τ, of 1{tᵢ ≥ τ} on (τ, θᵢ), which
      estimates the survival function G(τ ∣ θ) = P(Λ_θ ≥ τ) at all levels at once;
    - ``"conformal"``: split conformal, one cutoff for every θ, valid marginally over r;
    - ``"partition"``: split conformal within the cells of a regression tree on θ;
    - ``"auto"``: ``"quantile"`` when ``levels`` is given, ``"pvalue"`` otherwise.

    For a discrete statistic (`Statistic.discrete`), quantile cutoffs are projected onto
    the values the statistic takes at the calibration observations, so that an estimate
    just below an atom of Λ_θ does not lose the atom's probability (spec §7.2).

    Parameters
    ----------
    statistic : Statistic, optional
        The statistic that `fit` evaluates; with `fit_statistics` it may be given there.
    method : {"auto", "pvalue", "quantile", "conformal", "partition"}, optional
    levels : float or sequence of float, optional
        Confidence levels 1 − α in (0, 1). Required for ``"quantile"``, which fits one
        regression per level. For the other methods they set the budget warning's level
        and, for ``"partition"``, the cells' minimum size.
    estimator : optional
        The calibration learner. For ``"quantile"``, a callable ``level -> regressor``
        that returns an unfitted scikit-learn-compatible quantile regressor; for
        ``"pvalue"``, an unfitted scikit-learn-compatible classifier with
        ``predict_proba``, which should be non-increasing in its first feature, the
        cutoff τ. By default, scikit-learn's histogram gradient boosting (spec §7.6).

    Attributes
    ----------
    n_calibration : int or None
        The number of calibration pairs, None before fitting.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> model = fab.examples.Heteroscedastic(1)
    >>> theta = model.prior.sample(2000, rng=0)
    >>> x = model.simulate(theta, rng=1)
    >>> statistic = fab.Statistic(lambda x, theta: ((x - theta) ** 2)[:, 0])
    >>> calibrator = fab.Calibrator(statistic, levels=0.9).fit(theta, x, rng=2)
    >>> estimate = calibrator.critical_values([[0.0], [4.0]], 0.9)
    >>> exact = model.critical_value([[0.0], [4.0]], 0.9)
    >>> exact.round(2)
    array([0.24, 3.27])
    >>> bool(np.allclose(estimate, exact, rtol=0.1))  # learned from 2,000 pairs
    True
    """

    def __init__(
        self,
        statistic: Statistic | None = None,
        *,
        method: str = "auto",
        levels: Any = None,
        estimator: Any = None,
    ):
        if statistic is not None and not isinstance(statistic, Statistic):
            raise TypeError(f"statistic must be a fab.Statistic, got {type(statistic).__name__}")
        if method not in _METHODS:
            raise ValueError(f"method must be one of {', '.join(_METHODS)}, got {method!r}")
        levels_array = None if levels is None else np.unique(as_levels("levels", levels))
        if method == "auto":
            method = "quantile" if levels_array is not None else "pvalue"
        if method == "quantile" and levels_array is None:
            raise ValueError('method="quantile" needs levels, the confidence levels to fit')
        if estimator is not None and method not in ("quantile", "pvalue"):
            raise ValueError(f'estimator applies to "quantile" and "pvalue", not {method!r}')
        if method == "quantile" and estimator is not None and not callable(estimator):
            raise TypeError(
                'estimator for "quantile" must be a callable level -> unfitted regressor'
            )
        if method == "pvalue" and estimator is not None and not hasattr(estimator, "fit"):
            raise TypeError('estimator for "pvalue" must be an unfitted classifier with fit')
        self.statistic = statistic
        self.method = method
        self.levels = levels_array
        self.estimator = estimator
        self.n_calibration: int | None = None

    def fit(
        self,
        theta: Any,
        x: Any,
        *,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> "Calibrator":
        """Evaluate tᵢ = λ(xᵢ; θᵢ) on the calibration pairs, then fit the calibration.

        Parameters
        ----------
        theta : array_like, shape (n, p)
            The calibration parameters, drawn from the proposal r(θ).
        x : array_like or tensor, shape (n, *event_shape)
            One observation simulated at each θᵢ.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic and of the learner.
        batch_size : int, optional
            Passed to `Statistic.paired`.

        Returns
        -------
        Calibrator
            ``self``, fitted.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(500, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(fab.LogPosterior(model.posterior), method="conformal")
        >>> calibrator.fit(theta, x, rng=2).n_calibration
        500
        """
        if self.statistic is None:
            raise TypeError(
                "this calibrator has no statistic; pass one to Calibrator, or use "
                "fit_statistics(theta, t, statistic=...) with statistics computed elsewhere"
            )
        theta_array = as_parameters("theta", theta)
        x_array = as_observations("x", x)
        check_paired(theta_array, x_array)
        statistic_rng, fit_rng = as_rng(rng).spawn(2)
        t = self.statistic.paired(x_array, theta_array, batch_size=batch_size, rng=statistic_rng)
        self._observations = _distinct(x_array) if self._projects() else None
        return self._fit(theta_array, t, fit_rng)

    def fit_statistics(
        self,
        theta: Any,
        t: Any,
        *,
        statistic: Statistic | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> "Calibrator":
        """Fit the calibration on statistics tᵢ = λ(xᵢ; θᵢ) computed elsewhere.

        Parameters
        ----------
        theta : array_like, shape (n, p)
            The calibration parameters.
        t : array_like, shape (n,)
            The statistic at each calibration pair. NaN and −inf raise; +inf is kept.
        statistic : Statistic, optional
            The statistic that computed ``t``, required when the calibrator has none; it
            must be the calibrator's own when it has one.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of the learner.

        Returns
        -------
        Calibrator
            ``self``, fitted.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> theta = np.linspace(0, 1, 999)[:, None]
        >>> calibrator = fab.Calibrator(method="conformal")
        >>> calibrator.fit_statistics(theta, np.arange(999.0)).critical_values([[0.5]], 0.9)
        array([899.])
        """
        if statistic is not None:
            if self.statistic is not None and statistic is not self.statistic:
                raise ValueError(
                    "statistic differs from the calibrator's own; calibration and "
                    "inference must use the same statistic"
                )
            if not isinstance(statistic, Statistic):
                raise TypeError(
                    f"statistic must be a fab.Statistic, got {type(statistic).__name__}"
                )
            self.statistic = statistic
        theta_array = as_parameters("theta", theta)
        t_array = as_float64("t", t)
        if t_array.shape != (len(theta_array),):
            raise ValueError(
                f"t must have shape ({len(theta_array)},), one value per row of theta, "
                f"got {t_array.shape}"
            )
        _no_nan(t_array, "pair {}")
        self._observations = None
        if self._projects():
            warnings.warn(
                "the statistic is discrete, but without the calibration observations the "
                "cutoffs cannot be projected onto its values and may lose an atom's "
                "probability; use fit(theta, x) instead",
                CalibrationWarning,
                stacklevel=2,
            )
        return self._fit(theta_array, t_array, as_rng(rng))

    def critical_values(self, theta: Any, level: Any) -> FloatArray:
        """ĉ_α(θ) at each θ: the set at level 1 − α accepts θ when λ(x; θ) ≤ ĉ_α(θ).

        For ``"pvalue"`` it is inf{t : Ĝ(t ∣ θ) ≤ α}, found by bisection, so that
        λ ≤ ĉ_α(θ) agrees with p̂ > α up to a tie at the cutoff.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        level : float or sequence of float
            Confidence levels 1 − α in (0, 1); for ``"quantile"``, among the fitted
            levels.

        Returns
        -------
        ndarray, shape (n,) for one level or (n, k) for k levels
            +inf where every value of the statistic is accepted.

        Raises
        ------
        ValueError
            For a level a ``"quantile"`` calibrator was not fitted at, listing the
            fitted levels.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> theta = np.linspace(0, 1, 999)[:, None]
        >>> calibrator = fab.Calibrator(method="conformal", levels=[0.5, 0.9])
        >>> calibrator = calibrator.fit_statistics(theta, np.arange(999.0))
        >>> calibrator.critical_values([[0.0], [1.0]], [0.5, 0.9])
        array([[499., 899.],
               [499., 899.]])
        """
        method = self._fitted()
        theta_array = as_parameters("theta", theta, dim=self._dim)
        levels = as_levels("level", level)
        values = method.critical_values(theta_array, np.atleast_1d(levels))
        self._warn_extrapolation(theta_array)
        if self._observations is not None:
            values = self._project(values, theta_array)
        if np.isposinf(values).any():
            warnings.warn(
                f"the critical value is infinite at {np.isposinf(values).mean():.1%} of the "
                "parameter values and levels, so every value of the statistic is accepted "
                "there; a larger calibration set, or a lower level, gives a finite one",
                CalibrationWarning,
                stacklevel=2,
            )
        return values[:, 0] if levels.ndim == 0 else values

    def __repr__(self) -> str:
        fitted = "unfitted" if self.n_calibration is None else f"n={self.n_calibration}"
        return f"Calibrator(method={self.method!r}, {fitted})"

    def _projects(self) -> bool:
        return self.method == "quantile" and bool(getattr(self.statistic, "discrete", False))

    def _fit(self, theta: FloatArray, t: FloatArray, rng: np.random.Generator) -> "Calibrator":
        method: _methods._Method
        if self.method == "quantile":
            method = _methods.Quantile(cast(FloatArray, self.levels), self.estimator)
        elif self.method == "pvalue":
            method = _methods.PValue(self.estimator)
        elif self.method == "conformal":
            method = _methods.Conformal()
        else:
            method = _methods.Partition(self.levels)
        self._method = method.fit(theta, t, rng)
        self.n_calibration, self._dim = len(t), theta.shape[1]
        self._hashes = row_hashes(theta)
        self._center = theta.mean(axis=0)
        scale = theta.std(axis=0)
        self._scale = np.where(scale > 0, scale, 1.0)
        z = (theta - self._center) / self._scale
        self._neighbors = NearestNeighbors(n_neighbors=1).fit(z)
        distances = NearestNeighbors(n_neighbors=2).fit(z).kneighbors(z)[0][:, 1]
        stretch = (np.log(_FALSE_ALARM) / np.log(1 - _EXTRAPOLATION_QUANTILE)) ** (1 / self._dim)
        self._reach = float(np.quantile(distances, _EXTRAPOLATION_QUANTILE) * stretch)
        self._warn_budget(self.levels if self.levels is not None else [_DEFAULT_LEVEL])
        return self

    def _fitted(self) -> _methods._Method:
        if self.n_calibration is None:
            raise RuntimeError("the calibrator is not fitted; call fit or fit_statistics first")
        return self._method

    def _warn_budget(self, levels: Any) -> None:
        # n · α / m < 20: fewer than 20 calibration points beyond the cutoff in each of
        # the m neighborhoods, where the local coverage error's standard deviation exceeds
        # about α/4.5 (spec §7.7, S9); checked at the smallest α
        n, m = int(self.n_calibration or 0), self._method.neighborhoods(self._dim)
        level = float(np.max(levels))
        alpha = 1 - level
        needed = _methods.ceil(_BEYOND_CUTOFF * m / alpha)
        if n < needed:
            warnings.warn(
                f"{n} calibration pairs are few for level {level:g} with {m} "
                f"neighborhood{'s' if m > 1 else ''}: about {needed} would give 20 pairs "
                "beyond the cutoff in each, and the local coverage error grows as the "
                "number shrinks",
                CalibrationWarning,
                stacklevel=3,
            )

    def _warn_extrapolation(self, theta: FloatArray) -> None:
        z = (theta - self._center) / self._scale
        far = self._neighbors.kneighbors(z)[0][:, 0] > self._reach
        if far.any():
            warnings.warn(
                f"{far.sum()} of {len(theta)} parameter values lie in a gap of the "
                "calibration parameters or outside them, so the calibration extrapolates "
                "there; simulate calibration pairs that cover them",
                CalibrationWarning,
                stacklevel=3,
            )

    def _project(self, values: FloatArray, theta: FloatArray) -> FloatArray:
        # each cutoff moves up to the smallest value of λ(xᵢ; θ) at least as large, over
        # the distinct calibration observations: the cutoffs a non-randomized test can
        # use (spec §7.2, S15); a cutoff above all of them accepts the same observations
        atoms = cast(Statistic, self.statistic).grid(self._observations, theta)  # (n_distinct, n)
        projected = np.empty_like(values)
        for column in range(values.shape[1]):
            cutoff = values[:, column]
            upper = np.where(atoms >= cutoff, atoms, np.inf).min(axis=0)
            projected[:, column] = np.where(np.isfinite(upper), upper, cutoff)
        return projected


def _distinct(x: Any) -> Any:
    if from_package(x, "torch"):
        return import_torch().unique(x, dim=0)
    return np.unique(x, axis=0)
