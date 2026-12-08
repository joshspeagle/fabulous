"""Calibration of a test statistic's critical values or p-values as functions of θ."""

import contextlib
import copy
import warnings
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, clone
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.utils import gen_batches
from sklearn.utils.validation import check_is_fitted

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_float64,
    as_levels,
    as_observations,
    as_parameters,
    as_rng,
    check_paired,
    from_package,
    miscoverage,
    positive_int,
    read_only,
    row_keys,
    take,
    user_stacklevel,
    warn_reuse,
    with_nuisance,
)
from fabulous.calibration import _methods
from fabulous.grid import Grid, _as_grid
from fabulous.models import PosteriorModel, _hint
from fabulous.results import ConfidenceSets, PValues, _above
from fabulous.statistics import LogPosterior, Statistic, _no_nan
from fabulous.warnings import CalibrationWarning

__all__ = ["Calibrator"]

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
# At a vertex of a box-shaped proposal only 2⁻ᵖ of a ball around θ lies inside it, so
# the threshold doubles to keep 10⁻⁹ there. Distances are taken between distinct θ, so
# that several pairs simulated at one θ do not make d₉₉ zero.
_EXTRAPOLATION_QUANTILE = 0.99
_FALSE_ALARM = 1e-9
# the projection compares about 2²³ (observation, θ, level) entries at a time, 64 MB
_BLOCK_ENTRIES = 2**23


class Calibrator(BaseEstimator):
    """Critical values ĉ_α(θ) or p-values p̂(x; θ) of a statistic, calibrated at every θ.

    Fitted on calibration pairs (θᵢ, xᵢ) with θᵢ drawn from a proposal r(θ) and xᵢ
    simulated at θᵢ. Each method estimates the law of Λ_θ = λ(X; θ) as a function of θ:

    - ``"quantile"``: quantile regression of tᵢ = λ(xᵢ; θᵢ) on θᵢ at each level 1 − α,
      ĉ_α(θ) = inf{t : P(Λ_θ ≤ t) ≥ 1 − α};
    - ``"pvalue"``: a classifier, monotone in the cutoff τ, of 1{tᵢ ≥ τ} on (τ, θᵢ), which
      estimates the survival function G(τ ∣ θ) = P(Λ_θ ≥ τ) at all levels at once;
    - ``"quantile_conformal"``: ``"quantile"`` cross-fitted on 5 folds and shifted by the
      out-of-fold scores (CV+), whose mean coverage over r is at least 1 − 2α − √(2/n)
      in finite samples, at five fits' cost;
    - ``"marginal_conformal"``: split conformal, one cutoff for every θ, valid
      marginally over r;
    - ``"partition"``: split conformal within the cells of a regression tree on θ;
    - ``"auto"``: ``"quantile"`` when ``levels`` is given, ``"pvalue"`` otherwise.

    For a discrete statistic (`Statistic.discrete`), quantile cutoffs are projected onto
    the values the statistic takes at the calibration observations, so that an estimate
    just below an atom of Λ_θ does not lose the atom's probability, and ``"pvalue"``
    evaluates Ĝ(t ∣ θ) halfway between t and the next lower of those values, where the
    step function G is constant, rather than at its jump (spec §7.2).

    With nuisance parameters ν, the calibration parameters are (θ, ν), the statistic
    depends on θ alone, and the number p of parameters of interest is the number of
    columns of θ less the dimension of ``nuisance_grid``, or is given to `fit` as
    ``theta_dim`` (spec §9). Two strategies:

    - ``"max"``: calibrate on (θ, ν), then p̂(x; θ) = max over the nuisance grid of
      p̂(x; θ, ν) and ĉ_α(θ) = max over the grid of ĉ_α(θ, ν), the supremum p-value of
      the composite null θ = θ₀. Locally valid in (θ, ν) up to the calibration error
      and the grid's resolution, and conservative elsewhere;
    - ``"average"``: calibrate on θ alone, so that Λ_θ's law is averaged over the
      proposal's ν given θ. Valid at θ only on average over that ν: at a fixed ν the
      coverage can be far below 1 − α.

    The parameters are checked, and ``"auto"`` resolved, at `fit`, so that the calibrator
    follows scikit-learn's conventions: `get_params`, `set_params` and
    `sklearn.base.clone` work, and a clone shares the statistic or posterior.

    Parameters
    ----------
    statistic : Statistic or posterior, optional
        The statistic that `fit` evaluates and inference uses. A trained posterior, an
        `sbi` posterior or any object with ``log_prob(theta, x)``, stands for its
        log-posterior statistic, `LogPosterior` (λ(x; θ) = −log π̂(θ ∣ x)). Wrap a
        function as `Statistic` and a conditional distribution as `LogPosterior`.
        `fit_statistics` needs a statistic only for inference that evaluates it.
    method : str, default "auto"
        One of ``"auto"``, ``"pvalue"``, ``"quantile"``, ``"quantile_conformal"``,
        ``"marginal_conformal"`` and ``"partition"``.
    levels : float or sequence of float, optional
        Confidence levels 1 − α in (0, 1). Required for ``"quantile"`` and
        ``"quantile_conformal"``, which fit one regression per level. For the other
        methods they set the budget warning's level and, for ``"partition"``, the
        cells' minimum size. One level, given as a number or a sequence, is the scalar
        default ``level`` of `critical_values`, `contains` and `confidence_sets`.
    estimator : optional
        The calibration learner. For ``"quantile"`` and ``"quantile_conformal"``, an
        unfitted scikit-learn-compatible quantile regressor, or a pipeline that holds
        one, cloned for each level with its level set: CatBoost's ``loss_function`` or
        ``objective`` ``"Quantile"``, the parameter ``quantile``, or ``alpha`` beside
        ``loss="quantile"`` or ``objective="quantile"``; a ``loss``, ``objective`` or
        ``strategy`` must be the quantile one. Each fit is checked for the share of
        statistics it leaves above it; it is fitted to
        the standardized statistics (t − m)/s, m their median and s their
        interquartile range, and its predictions are mapped back, so it must not assume
        non-negative or raw-scale targets, and a learner whose fit ignores its targets
        has its predictions mapped back too (spec §7.6); for
        ``"pvalue"``, an unfitted scikit-learn-compatible classifier instance with
        ``predict_proba``, which should be non-increasing in its first feature, the
        cutoff τ. By default, the networks `fabulous.calibration.backends.NeuralQuantile`
        for ``"quantile"`` and ``"quantile_conformal"`` and
        `fabulous.calibration.backends.NeuralMonotone` for ``"pvalue"`` (spec §7.6).
    nuisance : {"max", "average"}, default "max"
        The strategy for nuisance parameters, used when θ has columns beyond the p
        parameters of interest.
    nuisance_grid : Grid or array_like, shape (g, q), optional
        The values of ν over which ``"max"`` takes its maximum; required for it. Each
        p-value or cutoff costs g evaluations of the calibration.
    random_state : numpy.random.Generator, int or None, optional
        The source of randomness of a fit: of a randomized statistic in `fit`, and of the
        learner. An integer gives the same fit each time; a `Generator` changes with each
        fit, so successive fits differ, and its clones each start from a copy of it. A
        legacy ``numpy.random.RandomState`` is refused.

    Attributes
    ----------
    statistic_ : Statistic or None
        The statistic the calibration was fitted with, which inference uses until the
        next fit; None after `fit_statistics` on a calibrator without one.
    method_ : str
        The method fitted, ``"auto"`` resolved.
    levels_ : ndarray, shape (k,) or None
        The sorted distinct levels, None when none were given.
    n_calibration_ : int
        The number of calibration pairs.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> model = fab.examples.Heteroscedastic(1)
    >>> theta = model.prior.sample(2000, rng=0)
    >>> x = model.simulate(theta, rng=1)
    >>> statistic = fab.Statistic(lambda theta, x: ((x - theta) ** 2)[:, 0])
    >>> calibrator = fab.Calibrator(statistic, levels=0.9, random_state=2).fit(theta, x)
    >>> estimate = calibrator.critical_values([[0.0], [4.0]], 0.9)
    >>> model.critical_value([[0.0], [4.0]], 0.9).round(2)  # the exact ones
    array([0.24, 3.27])
    >>> coverage = model.law([[0.0], [4.0]]).cdf(estimate)  # exact, from the model's law
    >>> local_error = np.sqrt(0.9 * 0.1 / 200)  # 2,000 pairs in 10 neighborhoods
    >>> bool(np.all(np.abs(coverage - 0.9) < 3 * local_error))
    True
    """

    def __init__(
        self,
        statistic: Any = None,
        *,
        method: str = "auto",
        levels: Any = None,
        estimator: Any = None,
        nuisance: str = "max",
        nuisance_grid: Any = None,
        random_state: np.random.Generator | int | None = None,
    ):
        self.statistic = statistic
        self.method = method
        self.levels = levels
        self.estimator = estimator
        self.nuisance = nuisance
        self.nuisance_grid = nuisance_grid
        self.random_state = random_state

    def fit(
        self,
        theta: Any,
        x: Any,
        *,
        theta_dim: int | None = None,
        batch_size: int | None = None,
    ) -> "Calibrator":
        """Evaluate tᵢ = λ(xᵢ; θᵢ) on the calibration pairs, then fit the calibration.

        Parameters
        ----------
        theta : array_like, shape (n, p) or (n, p + q)
            The calibration parameters, drawn from the proposal r(θ), followed by the
            nuisance parameters ν if there are any.
        x : array_like or tensor, shape (n, *event_shape)
            One observation simulated at each θᵢ, or at each (θᵢ, νᵢ).
        theta_dim : int, optional
            The number p of parameters of interest, the first columns of ``theta``; the
            remaining q are nuisances, handled by the calibrator's ``nuisance``
            strategy. By default, all but the q columns of ``nuisance_grid`` when it is
            given, and every column otherwise.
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
        >>> statistic = fab.LogPosterior(model.posterior)
        >>> calibrator = fab.Calibrator(statistic, method="marginal_conformal", random_state=2)
        >>> calibrator.fit(theta, x).n_calibration_
        500

        With a nuisance ν, the second column of the parameters of `OnOff`:

        >>> model = fab.examples.OnOff()
        >>> parameters = model.prior.sample(4000, rng=0)
        >>> x = model.simulate(parameters, rng=1)
        >>> statistic = fab.Statistic(model.evaluate, discrete=True)
        >>> nuisance_grid = fab.Grid.regular(model.nuisance_range, 9)
        >>> calibrator = fab.Calibrator(
        ...     statistic, method="partition", nuisance_grid=nuisance_grid, random_state=2
        ... )
        >>> calibrator = calibrator.fit(parameters, x, theta_dim=1)
        >>> calibrator.critical_values([[0.0], [2.5]], 0.9).shape
        (2,)
        """
        settings = self._resolve()
        if settings.statistic is None:
            raise TypeError(
                "this calibrator has no statistic; pass one to Calibrator, or use "
                "fit_statistics(theta, t) with statistics computed elsewhere"
            )
        theta_array = as_parameters("theta", theta)
        x_array = as_observations("x", x)
        check_paired(theta_array, x_array)
        p = self._split(theta_array, theta_dim, settings)
        statistic_rng, fit_rng = settings.rng.spawn(2)
        t = settings.statistic.paired(
            theta_array[:, :p], x_array, batch_size=batch_size, rng=statistic_rng
        )
        observations = _distinct(x_array) if _projects(settings) else None
        return self._fit(settings, theta_array, p, t, fit_rng, observations)

    def fit_statistics(
        self,
        theta: Any,
        t: Any,
        *,
        theta_dim: int | None = None,
    ) -> "Calibrator":
        """Fit the calibration on statistics tᵢ = λ(xᵢ; θᵢ) computed elsewhere.

        Parameters
        ----------
        theta : array_like, shape (n, p) or (n, p + q)
            The calibration parameters, followed by the nuisance parameters if any.
        t : array_like, shape (n,)
            The statistic at each calibration pair. NaN and −inf raise; +inf is kept.
        theta_dim : int, optional
            The number p of parameters of interest, as in `fit`.

        Returns
        -------
        Calibrator
            ``self``, fitted.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> theta = np.linspace(0, 1, 999)[:, None]
        >>> calibrator = fab.Calibrator(method="marginal_conformal")
        >>> calibrator.fit_statistics(theta, np.arange(999.0)).critical_values([[0.5]], 0.9)
        array([899.])
        """
        settings = self._resolve()
        theta_array = as_parameters("theta", theta)
        t_array = as_float64("t", t)
        if t_array.shape != (len(theta_array),):
            raise ValueError(
                f"t must have shape ({len(theta_array)},), one value per row of theta, "
                f"got {t_array.shape}"
            )
        _no_nan(t_array, "pair {}")
        p = self._split(theta_array, theta_dim, settings)
        if _projects(settings):
            warnings.warn(
                "the statistic is discrete, but without the calibration observations its "
                "values at θ are unknown, so its cutoffs or p-values cannot be placed "
                "relative to them and the sets may lose part of an atom's probability; use "
                "fit(theta, x) instead",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
        return self._fit(settings, theta_array, p, t_array, settings.rng, None)

    def critical_values(self, theta: Any, level: Any = None) -> FloatArray:
        """ĉ_α(θ) at each θ: the set at level 1 − α accepts θ when λ(x; θ) ≤ ĉ_α(θ).

        For ``"pvalue"`` it is inf{t : Ĝ(t ∣ θ) ≤ α}, found by bisection over the
        range of the calibration statistics, so that λ ≤ ĉ_α(θ) agrees with p̂ > α up
        to a tie at the cutoff wherever Ĝ is non-increasing in t. With a discrete
        statistic, p̂ reads Ĝ below each value (spec §7.2), and the critical value is the
        largest t whose p̂ exceeds α, for values the calibration observations take and
        values they do not. With an estimator of
        one's own, Ĝ is checked at each θ on 60 quantiles of the calibration
        statistics; an increase confined between two of them goes unseen.

        Each distinct θ is evaluated once, so repeating a θ, as the exact diagnostics
        do for each replicate, costs only the indexing; the extrapolation warning
        counts distinct values of θ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        level : float, sequence of float or None, optional
            Confidence levels 1 − α in (0, 1); for ``"quantile"`` and
            ``"quantile_conformal"``, among the fitted levels.
            None takes the calibrator's level when it was fitted at exactly one.

        Returns
        -------
        ndarray, shape (n,) for one level or (n, k) for k levels
            +inf where every value of the statistic is accepted.

        Raises
        ------
        ValueError
            For a level a ``"quantile"`` or ``"quantile_conformal"`` calibrator was not
            fitted at, listing the fitted levels; for a ``"pvalue"`` calibrator whose
            estimator's survival function increases in the cutoff at any of the θ, even
            where the cutoff there would be correct; without ``level``, for a calibrator
            not fitted at exactly one level.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> theta = np.linspace(0, 1, 999)[:, None]
        >>> calibrator = fab.Calibrator(method="marginal_conformal", levels=[0.5, 0.9])
        >>> calibrator = calibrator.fit_statistics(theta, np.arange(999.0))
        >>> calibrator.critical_values([[0.0], [1.0]], [0.5, 0.9])
        array([[499., 899.],
               [499., 899.]])
        """
        self._check_fitted()
        levels = self._levels(level)
        requested = np.atleast_1d(levels)
        if not isinstance(self._method, _methods.AtLevels):
            # the quantile methods accept only their fitted levels, checked at fit
            self._warn_budget(requested)
        theta_array, inverse = _distinct_rows(as_parameters("theta", theta, dim=self._dim))
        pairs = self._with_nuisance(theta_array)
        values = self._method.critical_values(pairs, requested)
        values = values.reshape(len(theta_array), -1, values.shape[1]).max(axis=1)
        self._warn_extrapolation(pairs)
        if self._observations is not None:
            values = self._project(values, theta_array)
        values = values[inverse]
        if np.isposinf(values).any():
            warnings.warn(
                f"the critical value is infinite at {np.isposinf(values).mean():.1%} of the "
                "parameter values and levels, so every value of the statistic is accepted "
                "there; a larger calibration set, or a lower level, gives a finite one",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
        return values[:, 0] if levels.ndim == 0 else values

    def contains(
        self,
        theta: Any,
        x: Any,
        level: Any = None,
        *,
        randomize: bool = False,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> BoolArray:
        """Whether θᵢ is in the confidence set of xᵢ, for paired held-out (θᵢ, xᵢ).

        Zᵢ = 1{θᵢ ∈ R_α(xᵢ)}, decided at θᵢ itself as `confidence_sets` decides at a
        grid point, so it needs no grid. These are the indicators `fabulous.coverage`
        takes. Costs n evaluations of the statistic, against n · m for sets on a grid of
        m points, and, for ``"pvalue"`` with a discrete statistic, one per distinct
        calibration observation and distinct θᵢ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
            The parameters of interest the observations were simulated at, the first p
            columns of the calibration's θ: ``theta_dim`` of them when `fit` was given
            it, and otherwise all but the last ``nuisance_grid.dim``.
        x : array_like or tensor, shape (n, *event_shape)
        level : float, sequence of float or None, optional
            Confidence levels in (0, 1); for ``"quantile"`` and ``"quantile_conformal"``,
            among the fitted levels.
            None takes the calibrator's level when it was fitted at exactly one.
        randomize : bool, default False
            Whether to use smoothed conformal p-values, as in `pvalues`.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic and of U.
        batch_size : int, optional
            Passed to `Statistic.paired`.

        Returns
        -------
        ndarray of bool, shape (n,) for a scalar level or (n, k) for a sequence of k levels

        Raises
        ------
        ValueError
            For a level a ``"quantile"`` or ``"quantile_conformal"`` calibrator was not
            fitted at, or without ``level`` for a calibrator not fitted at exactly one
            level.

        Warns
        -----
        DataReuseWarning
            When rows of ``theta`` are among the calibration parameters, with their
            count: coverage on calibration data is optimistic.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(3000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(fab.Waldo(model.posterior), levels=0.9, random_state=2)
        >>> calibrator = calibrator.fit(theta[:2000], x[:2000])
        >>> inside = calibrator.contains(theta[2000:], x[2000:])  # its level, 0.9
        >>> inside.shape
        (1000,)
        >>> inside.dtype
        dtype('bool')
        """
        self._check_fitted()
        levels = self._levels(level)
        requested = np.atleast_1d(levels)
        _check_randomize(randomize, self.method_)
        if isinstance(self._method, _methods.AtLevels):
            self._method.check_levels(requested)
        else:
            self._warn_budget(requested)
        statistic = self._check_statistic("contains")
        theta_array = as_parameters("theta", theta, dim=self._dim)
        x_array = as_observations("x", x)
        check_paired(theta_array, x_array)
        warn_reuse(self._shared(theta_array), len(theta_array))
        generator = as_rng("rng", rng)
        t = statistic.paired(theta_array, x_array, batch_size=batch_size, rng=generator)
        # after the statistic's draws, so that randomize leaves the statistic as it is
        u = generator.random(len(theta_array)) if randomize else None
        inside = self._accepts(t, theta_array, requested, u).T
        return inside[:, 0] if levels.ndim == 0 else inside

    def pvalues(
        self,
        grid: Any,
        x: Any,
        *,
        randomize: bool = False,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> PValues:
        """The calibrated p-values p̂(xᵢ; θⱼ) = Ĝ(λ(xᵢ; θⱼ) ∣ θⱼ) on a grid.

        The statistic is evaluated once for every observation and grid point, and, for
        ``"pvalue"`` with a discrete statistic, once more for every distinct calibration
        observation and distinct grid point, to read Ĝ below each value (spec §7.2).

        Parameters
        ----------
        grid : Grid or array_like, shape (m, p)
        x : array_like or tensor, shape (n, *event_shape)
        randomize : bool, default False
            Whether to use the smoothed conformal p-value p = P̂(Λ > t) + U · P̂(Λ = t),
            with the ties of the calibration statistics counted and one uniform draw U
            per observation, shared by its grid points and levels. Its sets cover
            exactly 1 − α on average over calibration sets, or within each cell for
            ``"partition"``, where ties or a discrete statistic make the default sets
            conservative (spec §7.2). For ``"marginal_conformal"`` and ``"partition"`` only.
            With a nuisance grid, the maximum over the grid of these p-values is valid
            but no longer exact.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic and of U.
        batch_size : int, optional
            Passed to `Statistic.grid`.

        Returns
        -------
        PValues
            Values of shape (n, m).

        Raises
        ------
        TypeError
            For ``"quantile"`` and ``"quantile_conformal"``, which give critical values at their
            fitted levels only,
            and with ``randomize`` for a method other than ``"marginal_conformal"`` and
            ``"partition"``.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(2000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> statistic = fab.LogPosterior(model.posterior)
        >>> calibrator = fab.Calibrator(statistic, method="marginal_conformal", random_state=2)
        >>> calibrator = calibrator.fit(theta, x)
        >>> calibrator.pvalues(fab.Grid.regular([-4, 4], 81), x[:3]).values.shape
        (3, 81)
        """
        self._check_fitted()
        if isinstance(self._method, _methods.AtLevels):
            raise TypeError(_methods.QUANTILE_PVALUES)
        return self._pvalues(x, grid, randomize, rng, batch_size, "pvalues")

    def confidence_sets(
        self,
        grid: Any,
        x: Any,
        level: Any = None,
        *,
        randomize: bool = False,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> ConfidenceSets:
        """The confidence sets R_α(xᵢ) on a grid, at one or several levels 1 − α.

        A grid point θⱼ is in the set when λ(xᵢ; θⱼ) ≤ ĉ_α(θⱼ) for ``"quantile"`` and
        ``"quantile_conformal"``, and
        when p̂(xᵢ; θⱼ) > α for the other methods, whose sets keep their `PValues`. The
        statistic is evaluated once for all levels, so the sets of several levels are
        nested.

        Parameters
        ----------
        grid : Grid or array_like, shape (m, p)
        x : array_like or tensor, shape (n, *event_shape)
        level : float, sequence of float or None, optional
            Confidence levels in (0, 1); for ``"quantile"`` and ``"quantile_conformal"``,
            among the fitted levels.
            None takes the calibrator's level when it was fitted at exactly one.
        randomize : bool, default False
            Whether to use smoothed conformal p-values, as in `pvalues`.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic and of U.
        batch_size : int, optional
            Passed to `Statistic.grid`.

        Returns
        -------
        ConfidenceSets
            With ``mask`` of shape (n, k, m), k the number of levels.

        Raises
        ------
        ValueError
            For a level a ``"quantile"`` or ``"quantile_conformal"`` calibrator was not
            fitted at, or without ``level`` for a calibrator not fitted at exactly one
            level, before the statistic is evaluated.
        TypeError
            With ``randomize`` for a method other than ``"marginal_conformal"`` and
            ``"partition"``.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(2000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(fab.Waldo(model.posterior), levels=0.9, random_state=2)
        >>> calibrator = calibrator.fit(theta, x)
        >>> sets = calibrator.confidence_sets(fab.Grid.regular([-4, 4], 161), [[0.0]], 0.9)
        >>> sets.mask.shape
        (1, 1, 161)
        """
        self._check_fitted()
        levels = np.atleast_1d(self._levels(level)).copy()
        _check_randomize(randomize, self.method_)
        if not isinstance(self._method, _methods.AtLevels):
            return self._pvalues(x, grid, randomize, rng, batch_size, "confidence_sets").sets(
                levels
            )
        # before the statistic, which may take long, is evaluated
        self._method.check_levels(levels)
        grid_object, t = self._statistic_on(x, grid, rng, batch_size, "confidence_sets")
        return ConfidenceSets._trusted(
            self._accepts(t, grid_object.points, levels),
            grid_object,
            levels,
            None,
            self._membership(x, batch_size),
        )

    def __sklearn_clone__(self) -> "Calibrator":
        # a posterior is shared, as Statistic.__sklearn_clone__ shares a statistic: a
        # model may be large, and may not be copyable
        parameters = self.get_params(deep=False)
        statistic = parameters.pop("statistic")
        cloned = {name: clone(value, safe=False) for name, value in parameters.items()}
        return type(self)(statistic=statistic, **cloned)

    def _warn_budget(self, levels: FloatArray) -> None:
        # the calibration's dimension, p + q under nuisance="max", is the scaler's
        _warn_budget(self._method, levels, self.n_calibration_, self._scaler.n_features_in_)

    def _levels(self, level: Any) -> FloatArray:
        if level is not None:
            return as_levels("level", level)
        if self.levels_ is None or len(self.levels_) != 1:
            fitted = "without levels" if self.levels_ is None else f"at {self.levels_.tolist()}"
            raise ValueError(f"level is required for a calibrator fitted {fitted}")
        return np.array(self.levels_[0])

    def _check_fitted(self) -> None:
        check_is_fitted(self, msg="the calibrator is not fitted; call fit or fit_statistics first")

    def _resolve(self) -> "_Settings":
        # the parameters, checked and "auto" resolved, at each fit, so that set_params
        # and clone see them as given (scikit-learn's convention); the fit stores them
        # only once it succeeds
        method = self.method
        if method != "auto" and method not in _methods.METHODS:
            names = ", ".join(["auto", *_methods.METHODS])
            raise ValueError(f"method must be one of {names}, got {method!r}")
        # read-only, as the learner shares it
        levels = (
            None if self.levels is None else read_only(np.unique(as_levels("levels", self.levels)))
        )
        if method == "auto":
            method = "quantile" if levels is not None else "pvalue"
        if issubclass(_methods.METHODS[method], _methods.AtLevels) and levels is None:
            raise ValueError(f"method={method!r} needs levels, the confidence levels to fit")
        if self.nuisance not in ("max", "average"):
            raise ValueError(f'nuisance must be "max" or "average", got {self.nuisance!r}')
        if self.nuisance == "average" and self.nuisance_grid is not None:
            raise ValueError('nuisance_grid is for nuisance="max"; "average" takes no grid')
        if method == "marginal_conformal" and self.nuisance_grid is not None:
            # its calibration does not depend on the parameters, so the maximum over ν
            # would return the marginal result at g times the cost
            raise ValueError(
                'nuisance_grid has no effect with method "marginal_conformal", whose cutoff '
                'is the same at every parameter; use "partition", "quantile" or "pvalue"'
            )
        grid = self.nuisance_grid
        grid = None if grid is None else _as_grid("nuisance_grid", grid)
        statistic = self.statistic
        if not isinstance(statistic, Statistic) and (
            isinstance(statistic, PosteriorModel) or from_package(statistic, "sbi")
        ):
            # an unconditional distribution or an sbi trainer gets the message below
            with contextlib.suppress(TypeError):
                statistic = LogPosterior(statistic)
        if statistic is not None and not isinstance(statistic, Statistic):
            raise TypeError(
                "statistic must be a fab.Statistic or a posterior with log_prob(theta, x), "
                f"got {type(statistic).__name__}; wrap a function fn(theta, x) as "
                "fab.Statistic(fn), and a conditional distribution as fab.LogPosterior(model)"
                + _hint(statistic, "posterior")
            )
        # the learner is checked here, before the statistic is evaluated; without levels,
        # the budget warning and partition's α_min use α = 0.05 (§7.7, S8)
        budget = levels if levels is not None else np.array([_DEFAULT_LEVEL])
        learner = _methods.METHODS[method](budget, self.estimator)
        rng = as_rng("random_state", self.random_state)
        return _Settings(statistic, method, levels, grid, learner, rng)

    def _pvalues(
        self, x: Any, grid: Any, randomize: bool, rng: Any, batch_size: int | None, name: str
    ) -> PValues:
        _check_randomize(randomize, self.method_)
        generator = as_rng("rng", rng)
        grid_object, t = self._statistic_on(x, grid, generator, batch_size, name)
        # one uniform draw per observation, after the statistic's, so that randomize=False
        # leaves the statistic's draws as they were
        u = generator.random(len(t)) if randomize else None
        draws = None if u is None else np.broadcast_to(u[:, None], t.shape)
        pvalues = PValues(self._pvalues_at(t, grid_object.points, draws), grid_object)
        pvalues._membership = self._membership(x, batch_size, u)
        return pvalues

    def _membership(
        self, x: Any, batch_size: int | None, u: FloatArray | None = None
    ) -> "_Membership":
        # a snapshot: a refit replaces the calibrator's fitted attributes, and the
        # caller may reuse the buffer of x, neither of which may change these sets
        x = as_observations("x", x)
        owned = x.detach().clone() if from_package(x, "torch") else read_only(np.array(x))
        return _Membership(copy.copy(self), owned, batch_size, u)

    def _pvalues_at(
        self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None
    ) -> FloatArray:
        # p̂ of t (..., N) at θ (N, p), each θ shared by the leading axes; with uniform
        # draws u of t's shape, the smoothed conformal p = P̂(Λ > t) + u · P̂(Λ = t); the
        # maximum over the nuisance grid, of size g, at each θ. In blocks of rows, so
        # that the tiled parameters stay bounded, as in the statistic's evaluation
        rows = t.reshape(-1, len(theta))
        draws = None if u is None else u.reshape(rows.shape)
        first = np.zeros(rows.shape, dtype=bool)
        if self._observations is not None:
            # a discrete statistic: "pvalue" reads Ĝ below each value (spec §7.2)
            method = cast(_methods.PValue, self._method)
            points = method.discrete_points(rows, self._around(rows, theta)[0])
            first = np.isneginf(points)
            rows = np.where(first, rows, points)
        points = self._with_nuisance(theta)
        g = len(points) // len(theta)
        values = np.empty_like(rows)
        for block in gen_batches(len(rows), max(1, _BLOCK_ENTRIES // len(points))):
            pairs = np.repeat(rows[block], g, axis=1).ravel()
            tiled = np.tile(points, (block.stop - block.start, 1))
            p = self._method.pvalues(pairs, tiled)
            if draws is not None:
                conformal = cast(_methods.Conformal | _methods.Partition, self._method)
                beyond = conformal.pvalues(pairs, tiled, strict=True)
                p = beyond + np.repeat(draws[block], g, axis=1).ravel() * (p - beyond)
            values[block] = p.reshape(-1, len(theta), g).max(axis=2)
        values[first] = 1.0
        self._warn_extrapolation(self._with_nuisance(_distinct_rows(theta)[0]))
        return values.reshape(t.shape)

    def _accepts(
        self, t: FloatArray, theta: FloatArray, levels: FloatArray, u: FloatArray | None = None
    ) -> BoolArray:
        # λ ≤ ĉ_α(θ) or p̂ > α for t (..., N) at θ (N, p), randomized with draws u of t's
        # shape: shape (..., k, N)
        if not isinstance(self._method, _methods.AtLevels):
            return _above(self._pvalues_at(t, theta, u), levels)
        return np.asarray(t[..., None, :] <= self.critical_values(theta, levels).T)

    def _statistic_on(
        self, x: Any, grid: Any, rng: Any, batch_size: int | None, name: str
    ) -> tuple[Grid, FloatArray]:
        # λ(xᵢ; θⱼ), (n, m), after the checks every inference shares
        statistic = self._check_statistic(name)
        grid_object = _as_grid("grid", grid)
        if grid_object.dim != self._dim:
            raise ValueError(
                f"grid must have {self._dim} parameters, as in the calibration, "
                f"got {grid_object.dim}"
            )
        t = statistic.grid(grid_object, x, batch_size=batch_size, rng=rng)
        return grid_object, t

    def _check_statistic(self, name: str) -> Statistic:
        if self.statistic_ is None:
            raise TypeError(
                f"{name} evaluates the statistic, and this calibrator has none; pass it to "
                "Calibrator(statistic) or set_params(statistic=...) before fitting"
            )
        return self.statistic_

    def _shared(self, theta: FloatArray) -> int:
        # how many rows of θ (n, p) were among the calibration's (spec §11.3)
        return int(np.isin(row_keys(theta), self._rows).sum())

    def _split(self, theta: FloatArray, theta_dim: int | None, settings: "_Settings") -> int:
        # the number p of parameters of interest, checked against the nuisance strategy and,
        # before the statistic is evaluated, against a "pvalue" classifier's constraint
        p = self._interest(theta, theta_dim, settings.nuisance_grid)
        if isinstance(settings.learner, _methods.PValue):
            grid = settings.nuisance_grid
            settings.learner.check_columns(p + (0 if grid is None else grid.dim))
        return p

    def _interest(self, theta: FloatArray, theta_dim: int | None, grid: Grid | None) -> int:
        d = theta.shape[1]
        if theta_dim is None:
            # with a nuisance grid, its dimension q fixes p = d − q, so that a clone,
            # which keeps the grid, fits the same columns (#73)
            q = 0 if grid is None else grid.dim
            if d <= q:
                raise ValueError(
                    f"theta has {d} columns, so it holds no parameter of interest beyond "
                    f"the {q} nuisance parameters of nuisance_grid"
                )
            return int(d - q)
        p = positive_int("theta_dim", theta_dim)
        if p > d:
            raise ValueError(f"theta_dim must be at most {d}, the columns of theta, got {p}")
        q = d - p
        if self.nuisance == "max" and q > 0 and grid is None:
            raise ValueError(
                f'nuisance="max" needs nuisance_grid, the values of the {q} nuisance '
                'parameters over which the maximum is taken; or use nuisance="average"'
            )
        if grid is not None and grid.dim != q:
            raise ValueError(
                f"nuisance_grid has dimension {grid.dim}, but theta has {q} "
                f"nuisance columns beyond theta_dim={p}"
            )
        return p

    def _with_nuisance(self, theta: FloatArray) -> FloatArray:
        # the calibration's parameters at θ (N, p): each θ paired with every point of
        # the nuisance grid, θ-major, (N · g, p + q); without nuisances the grid is one
        # point of dimension 0, and the pairs are θ itself
        return with_nuisance(theta, self._nuisance)

    def _fit(
        self,
        settings: "_Settings",
        theta: FloatArray,
        p: int,
        t: FloatArray,
        rng: np.random.Generator,
        observations: Any,
    ) -> "Calibrator":
        # "max" calibrates on (θ, ν), "average" on θ alone
        grid = settings.nuisance_grid
        nuisance = np.empty((1, 0)) if grid is None else grid.points
        theta = theta[:, : p + nuisance.shape[1]]
        scaler = StandardScaler().fit(theta)
        distinct = np.unique(scaler.transform(theta), axis=0)
        if len(distinct) < 2:
            raise ValueError(
                f"theta must hold at least two distinct parameter values, got {len(distinct)}"
            )
        # a fresh learner, so that a fit that fails leaves a fitted calibrator as it was
        method = settings.learner.fit(theta, t, rng)
        neighbors = NearestNeighbors(n_neighbors=1).fit(distinct)
        # kneighbors without points leaves each calibration point out of its own neighbors
        distances = neighbors.kneighbors()[0][:, 0]
        dim = theta.shape[1]
        stretch = 2 * (np.log(_FALSE_ALARM) / np.log(1 - _EXTRAPOLATION_QUANTILE)) ** (1 / dim)
        # before any state is replaced, so that a warning raised as an error leaves the
        # calibrator as it was
        _warn_budget(method, settings.levels, len(t), dim)
        self._method, self._scaler, self._neighbors = method, scaler, neighbors
        self._reach = float(np.quantile(distances, _EXTRAPOLATION_QUANTILE) * stretch)
        self.statistic_, self.method_ = settings.statistic, settings.method
        self.levels_ = settings.levels
        self._observations, self._dim, self.n_calibration_ = observations, p, len(t)
        self._nuisance = nuisance
        # the calibration θ, by row, for the data-reuse check of the diagnostics (§11.3)
        self._rows = np.unique(row_keys(theta[:, :p]))
        return self

    def _warn_extrapolation(self, points: FloatArray) -> None:
        # points from _with_nuisance: a value of θ extrapolates when any of its g pairs
        # with the nuisance grid does
        distances = self._neighbors.kneighbors(self._scaler.transform(points))[0][:, 0]
        far = (distances > self._reach).reshape(-1, len(self._nuisance)).any(axis=1)
        if far.any():
            warnings.warn(
                f"{far.sum()} of {len(far)} parameter values lie in a gap of the "
                "calibration parameters or outside them, so the calibration extrapolates "
                "there; simulate calibration pairs that cover them",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )

    def _project(self, values: FloatArray, theta: FloatArray) -> FloatArray:
        # each cutoff (N, k) at θ (N, p) moves relative to the values of the discrete
        # statistic at θ, by the method's rule (spec §7.2, S15); a cutoff above every
        # value, or infinite, stays where it is
        cutoffs = values.T
        below, above = self._around(cutoffs, theta)
        method = cast(_methods.AtLevels | _methods.PValue, self._method)
        moved = method.discrete_cutoffs(cutoffs, below, above)
        keep = ~np.isfinite(moved) | np.isposinf(cutoffs)
        return np.where(keep, cutoffs, moved).T

    def _around(self, t: FloatArray, theta: FloatArray) -> tuple[FloatArray, FloatArray]:
        # the largest value of λ(xᵢ; θ) over the distinct calibration observations below
        # each t (R, N) at θ (N, p), −inf where none, and the smallest at least t, inf
        # where none; in blocks of distinct θ and of t, so that the values and the
        # search stay bounded
        distinct, inverse = _distinct_rows(theta)
        below, above = np.empty_like(t), np.empty_like(t)
        for columns in gen_batches(
            len(distinct), max(1, _BLOCK_ENTRIES // len(self._observations))
        ):
            atoms = self._atoms(distinct[columns])
            mine = np.flatnonzero((inverse >= columns.start) & (inverse < columns.stop))
            for rows in gen_batches(len(t), max(1, _BLOCK_ENTRIES // len(mine))):
                found = _neighbors(t[rows][:, mine], atoms, inverse[mine] - columns.start)
                below[rows, mine], above[rows, mine] = found
        return below, above

    def _atoms(self, theta: FloatArray) -> FloatArray:
        # λ(xᵢ; θ) over the distinct calibration observations, (n_distinct, N)
        statistic = cast(Statistic, self.statistic_)
        return statistic.grid(theta, self._observations)


class _Settings(NamedTuple):
    statistic: Statistic | None
    method: str
    levels: FloatArray | None
    nuisance_grid: Grid | None
    learner: _methods._Method
    rng: np.random.Generator


def _distinct_rows(theta: FloatArray) -> tuple[FloatArray, npt.NDArray[np.intp]]:
    # the distinct rows of θ, and the index of each row among them
    _, first, inverse = np.unique(row_keys(theta), return_index=True, return_inverse=True)
    return theta[first], inverse


def _projects(settings: _Settings) -> bool:
    # whether the cutoffs or p-values use the discrete statistic's values (§7.2)
    statistic = settings.statistic
    return (
        issubclass(_methods.METHODS[settings.method], (_methods.AtLevels, _methods.PValue))
        and statistic is not None
        and statistic.discrete
    )


def _neighbors(
    t: FloatArray, atoms: FloatArray, column: npt.NDArray[np.intp]
) -> tuple[FloatArray, FloatArray]:
    # for each t (R, M), the largest of the atoms (n, C) of its column column[j] below t
    # (−inf where none) and the smallest at least t (inf where none), by one search
    # over the atoms sorted by (column, value): O((nC + RM) log(nC + RM)), where a
    # comparison of every t with every atom would cost n · R · M
    n = len(atoms)
    ordered = np.sort(atoms, axis=0).T.ravel()
    _, ranks = np.unique(np.concatenate([ordered, t.ravel()]), return_inverse=True)
    span = ranks.max() + 1
    keys = np.repeat(np.arange(atoms.shape[1]), n) * span + ranks[: ordered.size]
    queries = column * span + ranks[ordered.size :].reshape(t.shape)
    index = np.searchsorted(keys, queries)
    has_below = (index > 0) & ((index - 1) // n == column)
    has_above = (index < keys.size) & (index // n == column)
    below = np.where(has_below, ordered[np.maximum(index - 1, 0)], -np.inf)
    above = np.where(has_above, ordered[np.minimum(index, keys.size - 1)], np.inf)
    return below, above


def _warn_budget(method: _methods._Method, levels: FloatArray | None, n: int, dim: int) -> None:
    # n · α / m < 20: fewer than 20 calibration points beyond the cutoff in each of
    # the m neighborhoods, where the local coverage error's standard deviation exceeds
    # about α/4.5 (spec §7.7, S9); checked at the smallest α
    m = method.neighborhoods(dim)
    level = _DEFAULT_LEVEL if levels is None else float(levels.max())
    needed = int(np.ceil(_BEYOND_CUTOFF * m / miscoverage(level)))
    if n < needed:
        named = (
            f"{level:g}" if levels is not None else f"{level:g}, assumed as no levels were given,"
        )
        warnings.warn(
            f"{n} calibration pairs are few for level {named} with {m} "
            f"neighborhood{'s' if m > 1 else ''}: about {needed} would give 20 pairs "
            "beyond the cutoff in each, and the local coverage error grows as the "
            "number shrinks",
            CalibrationWarning,
            stacklevel=user_stacklevel(),
        )


def _check_randomize(randomize: Any, method: str) -> None:
    if not isinstance(randomize, bool | np.bool_):
        raise TypeError(f"randomize must be True or False, got {randomize!r}")
    if randomize and method not in ("marginal_conformal", "partition"):
        # an estimated P̂(Λ > t) is not exact, and randomizing "pvalue" with the next
        # calibration atom lowered coverage on Counting (DECISIONS #26)
        raise TypeError(
            f'randomize is for method "marginal_conformal" or "partition", whose p-values count '
            f'the ties of the calibration statistics, not for "{method}"'
        )


def _distinct(x: Any) -> Any:
    if from_package(x, "torch"):
        import torch

        return torch.unique(x, dim=0)
    return np.unique(x, axis=0)


class _Membership:
    # whether θᵢ is in the set of observation i, decided at θᵢ itself (spec §2.6), for
    # ConfidenceSets.contains, with the observation's own uniform draw u of a randomized
    # test; a class, so that sets pickle with their calibrator
    def __init__(
        self, calibrator: Calibrator, x: Any, batch_size: int | None, u: FloatArray | None
    ):
        self.calibrator, self.x, self.batch_size, self.u = calibrator, x, batch_size, u

    def __getitem__(self, rows: Any) -> "_Membership":
        u = None if self.u is None else self.u[rows]
        return _Membership(self.calibrator, take(self.x, rows), self.batch_size, u)

    def shared(self, theta: FloatArray) -> int:
        return self.calibrator._shared(theta)

    def warn_budget(self, levels: FloatArray) -> None:
        self.calibrator._warn_budget(levels)

    def __call__(self, theta: FloatArray, levels: FloatArray, rng: Any) -> BoolArray:
        statistic = cast(Statistic, self.calibrator.statistic_)
        t = statistic.paired(theta, self.x, batch_size=self.batch_size, rng=rng)
        return self.calibrator._accepts(t, theta, levels, self.u).T
