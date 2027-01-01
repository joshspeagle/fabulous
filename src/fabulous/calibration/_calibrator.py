import copy
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_float64,
    as_observations,
    as_parameters,
    as_rng,
    check_paired,
    column_names,
    positive_int,
    read_only,
    row_keys,
    warn_reuse,
)
from fabulous._sampled import SampledSets
from fabulous._warnings import warn
from fabulous.calibration._base import QUANTILE_PVALUES, AtLevels, Method, typical_size
from fabulous.calibration._budget import DEFAULT_LEVEL
from fabulous.calibration._discrete import Atoms, distinct_observations
from fabulous.calibration._extrapolation import Extrapolation
from fabulous.calibration._fitted import Fitted
from fabulous.calibration._inputs import Inputs, evaluate
from fabulous.calibration._misfit import check_pairs
from fabulous.calibration._quantile import pinball_loss
from fabulous.calibration._sampling import sample_sets
from fabulous.calibration._settings import (
    Settings,
    check_levels,
    check_randomize,
    interest_dim,
    requested_levels,
    resolve,
)
from fabulous.grid import Grid
from fabulous.results import ConfidenceSets, PValues, _check_pvalues
from fabulous.statistics import Statistic, _no_nan
from fabulous.warnings import CalibrationWarning

if TYPE_CHECKING:
    from fabulous.diagnostics import CoverageReport, PowerReport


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
    - ``"partition"``: split conformal within the cells of a regression tree on θ, grown on half
      of the pairs. A split whose sides do not both hold max(100, ⌈20/α⌉) pairs of the other
      half, with α of the highest level, is undone;
    - ``"auto"``: ``"quantile"`` when ``levels`` is given, ``"pvalue"`` otherwise.

    Give ``levels`` for two or more calibration parameters, where the levels are known.
    At the same number of pairs, the worst local coverage of ``"pvalue"`` was below that
    of ``"quantile"`` for two parameters of interest, and on one of two examples with a
    nuisance parameter.

    For a discrete statistic (`Statistic.discrete`), quantile cutoffs are projected onto
    the values the statistic takes at the calibration observations, so that an estimate
    just below an atom of Λ_θ does not lose the atom's probability, and ``"pvalue"``
    evaluates Ĝ(t ∣ θ) halfway between t and the next lower of those values, where the
    step function G is constant, rather than at its jump.

    With nuisance parameters ν, the calibration parameters are (θ, ν), the statistic
    depends on θ alone, and the number p of parameters of interest is the number of
    columns of θ less the dimension of ``nuisance_grid``, or is given to `fit` as
    ``theta_dim``. Two strategies:

    - ``"max"``: calibrate on (θ, ν), then p̂(x; θ) = max over the nuisance grid of
      p̂(x; θ, ν) and ĉ_α(θ) = max over the grid of ĉ_α(θ, ν), the supremum p-value of
      the composite null θ = θ₀. Locally valid in (θ, ν) up to the calibration error
      and the grid's resolution, and conservative elsewhere. The guarantee of
      ``"partition"`` is an average over each cell of (θ, ν), so its coverage can be lower
      at some ν: in a counting experiment, with a statistic that fixes the background, the
      worst coverage of its 90% sets was 0.80 with 20,000 pairs and 0.84 with 200,000;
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
        ``strategy`` must be the quantile one. It is fitted to the normal scores of the
        statistics, g(t) = Φ⁻¹(F̂(t)) with F̂ their empirical distribution, which are
        negative about half the time, and its predictions are mapped back by g⁻¹. A critical
        value that is linear in θ is a curve on this scale. Each fit is checked for the
        share of statistics it leaves above it. For ``"pvalue"``, an unfitted
        scikit-learn-compatible classifier instance with ``predict_proba``, which should be
        non-increasing in its first feature, the cutoff τ. By default, the networks
        `fabulous.calibration.backends.NeuralQuantile` for ``"quantile"`` and
        ``"quantile_conformal"`` and `fabulous.calibration.backends.NeuralMonotone` for
        ``"pvalue"``.
    nuisance : {"max", "average"}, default "max"
        The strategy for nuisance parameters, used when θ has columns beyond the p
        parameters of interest.
    nuisance_grid : Grid or array_like, shape (g, q), optional
        The values of ν over which ``"max"`` takes its maximum; required for it. Each
        p-value or cutoff costs g evaluations of the calibration. When θ is a data frame
        at `fit` and the grid has the name of one of its columns, the grid's names must be
        those of the last q columns, in the same order.
    random_state : numpy.random.Generator, int or None, optional
        The source of randomness of a fit: of a randomized statistic in `fit`, and of the
        learner. An integer gives the same fit each time; a `Generator` changes with each
        fit, so successive fits differ, and its clones each start from a copy of it. `score`
        without an ``rng`` derives its own from it and leaves a `Generator` as it was. A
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
    n_features_in_ : int
        The number of columns of the calibration θ, nuisance parameters included.
    feature_names_in_ : ndarray of str, shape (p,) or (p + q,)
        The names of those columns; defined only when θ was a data frame whose column names
        are all strings. The names of the parameters of interest in a data frame at inference
        must be the same in the same order, and so must those of a `Grid` that has one of them;
        a grid whose names are all others is taken to have labels for plots. Unnamed parameters
        are taken to be in that order.
    event_shape_ : tuple of int or None
        The shape of one calibration observation, None after `fit_statistics`. The
        observations at inference must have the same shape, since the calibration holds for
        the law of the statistic of such observations: another number of draws per
        observation gives it another law. When x is a data frame at `fit` and at inference,
        its column names must be the same too, in the same order.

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

        Warns
        -----
        CalibrationWarning
            When the pairs are few for a level, and where the pairs contradict the learned
            critical values or p-values: when more of the 100 pairs nearest to some θ (or 1%
            of the pairs, up to 1,000, if that is more) are outside their own sets than exact
            critical values would leave there. At most 5% of fits with exact critical values
            give the second warning. It is silent on a narrow or small error, so its absence
            is no evidence of coverage; diagnose with `fabulous.coverage`. It checks the levels
            given, or 0.9, and not ``"marginal_conformal"`` and ``"partition"``, whose critical
            values do not follow θ.

        Notes
        -----
        With the default learners, the check of the pairs takes about a tenth of the time of the
        fit at 100,000 pairs, and less at 10,000. Where it first finds an excess, it evaluates
        the pairs beyond their critical values there again: at each point of ``nuisance_grid``
        under ``nuisance="max"``, and, for a discrete statistic, with up to 1,000 evaluations of
        the statistic for each such pair.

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
        >>> statistic = model.statistic()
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
        names = column_names(theta)
        p = interest_dim(theta_array.shape[1], names, theta_dim, settings)
        statistic_rng, fit_rng = settings.rng.spawn(2)
        t = evaluate(
            settings.statistic.paired,
            theta_array[:, :p],
            x_array,
            batch_size,
            statistic_rng,
        )
        atoms = (
            Atoms(settings.statistic, distinct_observations(x_array), typical_size(t))
            if settings.uses_atoms
            else None
        )
        event_shape = tuple(x_array.shape[1:])
        inputs = Inputs(p, theta_array.shape[1], names, event_shape, column_names(x))
        return self._fit(settings, theta_array, inputs, t, fit_rng, atoms)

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
            The statistic at each calibration pair. NaN and −inf raise; +inf is kept, as the
            largest value of the statistic.
        theta_dim : int, optional
            The number p of parameters of interest, as in `fit`.

        Returns
        -------
        Calibrator
            ``self``, fitted.

        Warns
        -----
        CalibrationWarning
            As `fit`.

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
        names = column_names(theta)
        p = interest_dim(theta_array.shape[1], names, theta_dim, settings)
        if settings.uses_atoms:
            warn(
                "the statistic is discrete, but without the calibration observations its "
                "values at θ are unknown, so its cutoffs or p-values cannot be placed "
                "relative to them and the sets may lose part of an atom's probability; use "
                "fit(theta, x) instead",
                CalibrationWarning,
            )
        inputs = Inputs(p, theta_array.shape[1], names)
        return self._fit(settings, theta_array, inputs, t_array, settings.rng, None)

    def critical_values(self, theta: Any, level: Any = None) -> FloatArray:
        """ĉ_α(θ) at each θ: the set at level 1 − α accepts θ when λ(x; θ) ≤ ĉ_α(θ).

        For ``"pvalue"`` it is inf{t : Ĝ(t ∣ θ) ≤ α}, found by bisection over the
        range of the calibration statistics, so that λ ≤ ĉ_α(θ) agrees with p̂ > α up
        to a tie at the cutoff wherever Ĝ is non-increasing in t. With a discrete
        statistic, p̂ reads Ĝ below each value, and the critical value is the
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
            +inf where every finite value of the statistic is accepted. An infinite one is
            accepted there too, as is exact where the statistic is infinite with a probability
            above α, with two exceptions, where no calibration pair shows that infinite
            statistics occur: at a θ outside the calibration parameters or in a gap between
            them, and for ``"pvalue"`` when every calibration statistic is finite. With
            infinite statistics at some θ alone, or very rare ones, the ``"pvalue"`` value can
            be +inf at other θ too, where the sets are then larger than they need to be.
            For a discrete statistic, the value holds the tolerance within which a statistic
            counts as one of its values.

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
        levels = requested_levels(level, self.levels_)
        requested = np.atleast_1d(levels)
        if not isinstance(self._method, AtLevels):
            # the quantile methods accept only their fitted levels, checked at fit
            self._fitted.warn_budget(requested)
        theta_array = self._fitted.inputs.parameters(theta)
        values = self._fitted.critical_values(theta_array, requested)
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
        grid point, so it needs no grid. These are the indicators from which `coverage`
        estimates the local coverage. Costs n evaluations of the statistic, against n · m
        for sets on a grid of m points. With a discrete statistic, ``"quantile"``,
        ``"quantile_conformal"`` and ``"pvalue"`` also evaluate it at every distinct calibration
        observation for each distinct θᵢ.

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
        statistic, levels = self._check_membership(level, "contains")
        requested = np.atleast_1d(levels)
        inside = self._contains(statistic, theta, x, requested, randomize, rng, batch_size)[2]
        return inside[:, 0] if levels.ndim == 0 else inside

    def score(
        self,
        theta: Any,
        x: Any,
        *,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> float:
        """The negative mean pinball loss of the critical values on held-out pairs (θᵢ, xᵢ).

        With tᵢ = λ(xᵢ; θᵢ) and ρ_q(e) = max(q e, (q − 1) e), it is the mean over the pairs and
        the fitted levels 1 − α of −ρ_{1−α}(g(tᵢ) − g(ĉ_α(θᵢ))). The map g(t) = Φ⁻¹(F̂(t)) gives
        the normal scores by the empirical distribution F̂ of the held-out tᵢ. The learners of
        ``"quantile"`` are fitted on this scale, with F̂ of the calibration statistics. On the
        scale of the statistic itself, the θ where it varies most would decide the score.

        The expected loss is least at the exact critical values, so a higher score is better.
        Use it to compare calibrators of one statistic at the same levels on the same pairs. It
        orders them by about a weighted mean over θ of the squared coverage error. It does not
        measure coverage: most of the loss remains at the exact critical values, and
        calibrators with nearly equal scores can differ in their lowest coverage over θ, for
        example beside a step in the law of the statistic. A θ where that law is narrow compared
        with the spread of all the statistics hardly counts. With a discrete statistic of few
        values the score orders calibrators poorly. `coverage` estimates the coverage. With
        several levels, those nearest to 0.5 have the largest loss and weigh most.

        scikit-learn's ``GridSearchCV``, ``cross_val_score`` and ``learning_curve`` use it when
        no ``scoring`` is given.

        Parameters
        ----------
        theta : array_like, shape (n, p) or (n, p + q)
            The parameters the observations were simulated at. Nuisance parameters may follow
            those of interest, as in `fit`, and do not enter the score.
        x : array_like or tensor, shape (n, *event_shape)
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic. By default it is derived from
            ``random_state``, apart from that of the fit, so that an integer there gives the
            same score each time and the candidates of a search the same draws.
        batch_size : int, optional
            Passed to `Statistic.paired`.

        Returns
        -------
        float
            At most 0. A calibrator without ``levels`` is scored at 0.95, the level of its
            budget warning.

        Raises
        ------
        ValueError
            For a calibrator with a ``nuisance_grid``. Its critical value is the largest over
            ν, larger than the quantile that the loss measures, so the loss would favor a
            learner whose critical values are too small. Also when every statistic is infinite.

        Warns
        -----
        DataReuseWarning
            When rows of ``theta`` are among the calibration parameters, with their count: the
            score is too high on calibration data. ``learning_curve``, ``HalvingGridSearchCV``
            and a search with ``return_train_score=True`` score the pairs of each fit, and so
            warn. There is no warning when 1% or more of the calibration parameters repeat an
            earlier one, as in a design with several pairs at each θ, since pairs held out of
            such a design share parameters with it.

        Examples
        --------
        >>> import fabulous as fab
        >>> from fabulous.calibration.backends import boosting_quantile
        >>> from sklearn.model_selection import GridSearchCV
        >>> model = fab.examples.Heteroscedastic()
        >>> theta = model.prior.sample(3000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(
        ...     model.statistic(), levels=0.9, estimator=boosting_quantile(), random_state=2
        ... )
        >>> search = GridSearchCV(calibrator, {"estimator__max_iter": [3, 100]}, cv=3)
        >>> search.fit(theta, x).best_params_
        {'estimator__max_iter': 100}
        """
        self._check_fitted()
        fitted = self._fitted
        if fitted.nuisance_points.shape[1]:
            raise ValueError(
                "score compares critical values with quantiles of the statistic, and with a "
                "nuisance_grid they are the largest over the nuisance parameters, above those "
                "quantiles; check the coverage with fabulous.coverage_exact"
            )
        statistic = self._check_statistic("score")
        theta_array = fitted.inputs.interest_of(theta)
        x_array = fitted.inputs.observations(x)
        check_paired(theta_array, x_array)
        # a cross-validation of a design that repeats its θ would warn in every fold, while draws
        # in float32 repeat a few by chance
        if len(fitted.theta_keys) > 0.99 * fitted.n:
            warn_reuse(fitted.shared(theta_array), len(theta_array))
        if rng is None:
            # a seed from a copy, so that a score changes no later fit
            generator = copy.deepcopy(as_rng("random_state", self.random_state))
            rng = int(generator.integers(2**63))
        t = evaluate(statistic.paired, theta_array, x_array, batch_size, rng)
        levels = np.array([DEFAULT_LEVEL]) if self.levels_ is None else self.levels_
        return -pinball_loss(t, fitted.critical_values(theta_array, levels), levels)

    def coverage(
        self,
        theta: Any,
        x: Any,
        level: Any = None,
        *,
        grid: Any = None,
        n_boot: int = 100,
        bins: int = 10,
        axes: Any = None,
        randomize: bool = False,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> "CoverageReport":
        """Estimate the coverage C(θ) of the sets from held-out pairs (θᵢ, xᵢ).

        It is `fabulous.coverage` of the indicators 1{θᵢ ∈ R_α(xᵢ)} that `contains`
        gives, so it needs no grid of sets. It costs what `contains` costs and
        ``n_boot + 1`` classifier fits. The pairs must be simulated apart from the
        calibration pairs and from those that trained the model.

        Parameters
        ----------
        theta : array_like, shape (n, p)
            The parameters of interest the observations were simulated at.
        x : array_like or tensor, shape (n, *event_shape)
        level : float or None, optional
            One confidence level in (0, 1); for ``"quantile"`` and
            ``"quantile_conformal"``, a fitted one.
            None takes the calibrator's level when it was fitted at exactly one.
        grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
            Where to report C(θ); by default at ``theta``, or its ``axes`` columns. It is not a
            grid of sets, and corresponds to the ``report_grid`` of `power` and
            `fabulous.diagnose`.
        n_boot, bins, axes : optional
            The refits of the band, the most cells of the binned estimate and the columns
            of θ to estimate over, by index or by the calibration's names, as in
            `fabulous.coverage`.
        randomize : bool, default False
            Whether to use smoothed conformal p-values, as in `pvalues`.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness, given to `contains` and then to `fabulous.coverage`.
        batch_size : int, optional
            Passed to `Statistic.paired`.

        Returns
        -------
        CoverageReport
            With the names of ``grid``, or without them those of the calibration's θ.

        Raises
        ------
        ValueError
            For several levels, or a level that `contains` refuses.

        Warns
        -----
        DataReuseWarning
            When rows of ``theta`` are among the calibration parameters, with their
            count: coverage on calibration data is optimistic.
        DiagnosticWarning
            For few pairs, few refits and points of ``grid`` outside the held-out θ, as
            `fabulous.coverage`.
        GridWarning
            For a pair such as ``(-3, 3)`` as ``grid``, which is read as two values of θ.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(3000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
        >>> calibrator = calibrator.fit(theta[:2000], x[:2000])
        >>> report = calibrator.coverage(theta[2000:], x[2000:], grid=[[0.0]], n_boot=39, rng=3)
        >>> report.level
        0.9
        >>> bool(abs(report.estimate[0] - 0.9) < 0.05)
        True
        """
        # imported here, since the diagnostics import the calibrator
        from fabulous.diagnostics import coverage
        from fabulous.diagnostics._estimate import _report_options
        from fabulous.diagnostics._regions import _as_level

        level = float(self._check_membership(_as_level(level), "coverage")[1])
        # before the statistic is evaluated at every pair
        theta = self._fitted.inputs.parameters(theta)
        positive_int("bins", bins)
        names = self._fitted.inputs.labels
        _, axes, grid = _report_options(theta, n_boot, axes, grid, names)
        inside = self.contains(theta, x, level, randomize=randomize, rng=rng, batch_size=batch_size)
        report = coverage(
            inside, theta, grid=grid, level=level, n_boot=n_boot, bins=bins, axes=axes, rng=rng
        )
        report._name(names)
        return report

    def power(
        self,
        grid: Any,
        theta: Any,
        x: Any,
        level: Any = None,
        *,
        report_grid: Any = None,
        n_boot: int = 100,
        axes: Any = None,
        randomize: bool = False,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> "PowerReport":
        """Estimate the expected volume V(θ) of the sets from held-out pairs (θᵢ, xᵢ).

        It is `fabulous.power` of the `confidence_sets` of the xᵢ on ``grid``, and costs
        n · m evaluations of the statistic and ``n_boot + 1`` regression fits.

        Parameters
        ----------
        grid : Grid or array_like, shape (m, p)
            The grid of the sets, on which their volumes are measured. It should hold the
            sets of all n observations.
        theta : array_like, shape (n, p)
            The parameters of interest the observations were simulated at.
        x : array_like or tensor, shape (n, *event_shape)
        level : float or None, optional
            One confidence level, as in `coverage`.
        report_grid : Grid or array_like, shape (k, p) or (k, len(axes)), optional
            Where to report V(θ), the ``grid`` of `fabulous.power`; by default at
            ``theta``, or its ``axes`` columns.
        n_boot, axes : optional
            The refits of the band and the columns of θ to estimate over, by index or by the
            calibration's names, as in `fabulous.power`.
        randomize : bool, default False
            Whether to use smoothed conformal p-values, as in `pvalues`.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness, given to `confidence_sets` and then to
            `fabulous.power`.
        batch_size : int, optional
            Passed to `Statistic.grid`.

        Returns
        -------
        PowerReport
            With the names of ``report_grid``, or without them those of ``grid`` or of the
            calibration's θ.

        Raises
        ------
        ValueError
            For several levels, or a level that `confidence_sets` refuses.

        Warns
        -----
        DataReuseWarning
            When rows of ``theta`` are among the calibration parameters, with their count.
        GridWarning
            When sets reach the grid's boundary or are too narrow for it, as
            `ConfidenceSets`: their volumes are then inaccurate.
        DiagnosticWarning
            For few pairs, few refits and points of ``report_grid`` outside the held-out
            θ, as `fabulous.power`.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = np.random.default_rng(0).uniform(-10, 10, (3000, 1))
        >>> calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
        >>> calibrator = calibrator.fit(theta, model.simulate(theta, rng=1))
        >>> held_out = model.prior.sample(1000, rng=3)
        >>> x = model.simulate(held_out, rng=4)
        >>> grid = fab.Grid.regular([-9.5, 9.5], 381)
        >>> report = calibrator.power(grid, held_out, x, report_grid=[[0.0]], n_boot=0, rng=5)
        >>> report.estimate.shape
        (1,)
        """
        from fabulous.diagnostics import power
        from fabulous.diagnostics._estimate import _report_options
        from fabulous.diagnostics._regions import _as_level

        level = float(self._check_membership(_as_level(level), "power")[1])
        # before the statistic is evaluated at every grid point
        theta = self._fitted.inputs.parameters(theta)
        check_paired(theta, self._fitted.inputs.observations(x))
        names = self._fitted.inputs.labels
        _, axes, where = _report_options(theta, n_boot, axes, report_grid, names, "report_grid")
        sets = self.confidence_sets(
            grid, x, level, randomize=randomize, rng=rng, batch_size=batch_size
        )
        return power(sets, theta, grid=where, n_boot=n_boot, axes=axes, rng=rng)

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
        observation and distinct grid point, to read Ĝ below each value.
        ``"marginal_conformal"`` and ``"partition"`` need none of these. The
        calibration runs in blocks, so that its memory beside the statistic's is about
        that of the p-values.

        Parameters
        ----------
        grid : Grid or array_like, shape (m, p)
            Without names, it takes those of the calibration's θ, if any.
        x : array_like or tensor, shape (n, *event_shape)
        randomize : bool, default False
            Whether to use the smoothed conformal p-value p = P̂(Λ > t) + U · P̂(Λ = t),
            with the ties of the calibration statistics counted and one uniform draw U
            per observation, shared by its grid points and levels. Its sets cover
            exactly 1 − α on average over calibration sets, or within each cell for
            ``"partition"``, where ties or a discrete statistic make the default sets
            conservative. For ``"marginal_conformal"`` and ``"partition"`` only.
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
        if isinstance(self._method, AtLevels):
            raise TypeError(QUANTILE_PVALUES)
        return self._pvalues(x, grid, randomize, rng, batch_size, "pvalues")

    def pvalues_at(
        self,
        theta: Any,
        x: Any,
        *,
        randomize: bool = False,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> FloatArray:
        """The calibrated p-values p̂(xᵢ; θᵢ) of paired (θᵢ, xᵢ).

        They are the p-values `pvalues` gives at a grid point, evaluated at θᵢ itself, so
        that p̂(xᵢ; θᵢ) > α where `contains` finds θᵢ in the set at level 1 − α. At
        held-out pairs with a continuous statistic, exact p-values are uniform on (0, 1)
        at every θ. The cost is that of `contains`.

        Parameters
        ----------
        theta : array_like, shape (n, p)
            One value of the parameters of interest per observation. To test one θ for
            several observations, repeat it.
        x : array_like or tensor, shape (n, *event_shape)
        randomize : bool, default False
            Whether to use smoothed conformal p-values, as in `pvalues`.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic and of U.
        batch_size : int, optional
            Passed to `Statistic.paired`.

        Returns
        -------
        ndarray, shape (n,)

        Raises
        ------
        TypeError
            As `pvalues`, for ``"quantile"`` and ``"quantile_conformal"`` and for
            ``randomize`` with a method that has no smoothed p-value.

        Warns
        -----
        DataReuseWarning
            When rows of ``theta`` are among the calibration parameters, with their count.
            The match is by θ alone, so a test of one θ₀ for a new observation can ignore the
            warning when θ₀ is also a calibration value.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(2000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> statistic = fab.LogPosterior(model.posterior)
        >>> calibrator = fab.Calibrator(statistic, method="marginal_conformal", random_state=2)
        >>> calibrator = calibrator.fit(theta, x)
        >>> calibrator.pvalues_at([[0.013], [2.5]], x[:2]).shape
        (2,)
        """
        self._check_fitted()
        if isinstance(self._method, AtLevels):
            raise TypeError(f"pvalues_at gives p-values, and {QUANTILE_PVALUES}")
        statistic = self._check_statistic("pvalues_at")
        theta_array, t, u = self._at_pairs(statistic, theta, x, randomize, rng, batch_size)
        values = self._pvalues_at(t, theta_array, u)
        _check_pvalues(values)
        return values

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
        nested. For four or more parameters, use `sample_sets`, which needs no grid.

        The cost is one evaluation of the statistic for each observation and grid point. With a
        discrete statistic, ``"quantile"``, ``"quantile_conformal"`` and ``"pvalue"`` also
        evaluate it at every distinct calibration observation for each distinct grid point.

        Parameters
        ----------
        grid : Grid or array_like, shape (m, p)
            Without names, it takes those of the calibration's θ, if any.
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
        levels = np.atleast_1d(requested_levels(level, self.levels_)).copy()
        check_randomize(randomize, self.method_)
        if not isinstance(self._method, AtLevels):
            return self._pvalues(x, grid, randomize, rng, batch_size, "confidence_sets").sets(
                levels
            )
        # before the statistic, which may take long, is evaluated
        levels = check_levels(levels, self._method.levels)
        grid_object, x_array, t = self._statistic_on(x, grid, rng, batch_size, "confidence_sets")
        return ConfidenceSets._trusted(
            self._fitted.accepts(t, grid_object.points, levels),
            grid_object,
            levels,
            None,
            self._fitted.membership(x_array, batch_size),
        )

    def sample_sets(
        self,
        x: Any,
        level: Any = None,
        *,
        error: float = 0.02,
        max_calls: int = 125_000,
        support: Any = None,
        start: Any = None,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> SampledSets:
        """The volumes, intervals and members of the confidence sets R_α(xᵢ), without a grid.

        Use it for four or more parameters, where a regular grid needs too many points. Each θ is
        tested as `contains` tests it. For each observation and level the method

        1. finds an ellipsoid that holds the set, from draws of θ near it (``start``);
        2. tests uniform draws in the ellipsoid until the relative standard error of the volume
           is at most ``error``. If members lie at its edge, it is enlarged by 10% and the draws
           are repeated, once;
        3. searches from the members for the smallest and largest value of each parameter.

        Parts of a set can be missed, and an interval can be too short: see `SampledSets`.

        Parameters
        ----------
        x : array_like or tensor, shape (n, *event_shape)
        level : float, sequence of float or None, optional
            Confidence levels in (0, 1); for ``"quantile"`` and ``"quantile_conformal"``,
            among the fitted levels.
            None takes the calibrator's level when it was fitted at exactly one. Each level is
            sampled on its own.
        error : float, default 0.02
            The relative standard error of the volume at which the draws stop, which takes at
            most about 1 / error² members.
        max_calls : int, default 125,000
            The largest number of θ tested for each observation and level, at least 10,000. The
            search for the intervals takes at most half of them. With the default it is shortened
            for more than 11 parameters, where its ends are less accurate. A set that fills less
            than about 2% of its ellipsoid, as strongly curved ones do, needs more than the
            default for an ``error`` of 0.02.
        support : array_like, shape (p, 2), optional
            The lower and upper bound of each parameter's possible values, as in `Grid`; a pair
            for p = 1. A θ outside them is in no set, and the statistic is not evaluated there.
            Unbounded by default.
        start : posterior or array_like, optional
            Where to look for the sets: a posterior that `LogPosterior` accepts and that has
            ``sample(n, x, *, rng)``, or draws of θ, of shape (s, p) for all observations or
            (n, s, p), with at least 2p + 1 distinct rows. Draws about as wide as the sets serve
            best. For a prior, pass draws of it, ``prior.sample(2000, rng=...)``. The start decides
            which parts of a set are found, and never whether a θ is in it. By default it is the
            posterior of a `LogPosterior`, `PosteriorRatio` or `Waldo` statistic.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness. Each observation has random numbers of its own, set by its
            place in x. A statistic that draws random numbers, as `Waldo` from a posterior does,
            draws the same ones at every θ of one observation.
        batch_size : int, optional
            Passed to `Statistic.grid`.

        Returns
        -------
        SampledSets

        Raises
        ------
        TypeError
            For a statistic without a posterior that can be sampled, when ``start`` is not given.
        ValueError
            For a level a ``"quantile"`` or ``"quantile_conformal"`` calibrator was not
            fitted at, or without ``level`` for a calibrator not fitted at exactly one level.
            Also when the statistic is NaN at a θ near a set, as beyond a bound of θ; pass
            ``support`` then.

        Warns
        -----
        SamplingWarning
            When sets were not found, when volumes have a larger error than ``error`` after
            ``max_calls`` tests, and when sets reach the edge of the enlarged ellipsoid or extend
            past it; each once, with counts.
        CalibrationWarning
            When members of the sets lie outside the calibration parameters. The other θ that
            are tested give no warning.

        Notes
        -----
        A Gaussian model with the default learner took 15,000 tests for a set of one parameter
        and 27,000 for one of 5, about 0.1 s with a fast statistic. Each test evaluates the
        statistic and the calibration once. With ``"quantile"``, ``"quantile_conformal"`` or
        ``"pvalue"``, a discrete statistic is also evaluated at every distinct calibration
        observation for each θ. That took 0.1 s for a set with 38 distinct counts, and 15 s with
        6,900 pairs of counts.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean(3)
        >>> theta = model.prior.sample(20_000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(model.posterior, method="marginal_conformal", levels=0.9)
        >>> sets = calibrator.fit(theta, x).sample_sets([[1.0, -0.5, 2.0]], rng=2)
        >>> sets.intervals().shape
        (1, 1, 3, 2)
        >>> bool(abs(sets.volume[0, 0] / 46.8 - 1) < 0.1)  # a ball, of volume 46.8 without error
        True
        """
        levels = np.atleast_1d(self._check_membership(level, "sample_sets")[1]).copy()
        return sample_sets(
            self._fitted,
            self._fitted.inputs.observations(x),
            levels,
            error=error,
            max_calls=max_calls,
            support=support,
            start=start,
            rng=rng,
            batch_size=batch_size,
        )

    def __sklearn_clone__(self) -> "Calibrator":
        # a posterior is shared, as Statistic.__sklearn_clone__ shares a statistic: a
        # model may be large, and may not be copyable
        parameters = self.get_params(deep=False)
        statistic = parameters.pop("statistic")
        cloned = {name: clone(value, safe=False) for name, value in parameters.items()}
        return type(self)(statistic=statistic, **cloned)

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        # unpickling and copying restore every array as writable
        if state.get("levels_") is not None:
            read_only(state["levels_"])

    @property
    def _method(self) -> Method:
        return self._fitted.method

    def _check_fitted(self) -> None:
        check_is_fitted(self, msg="the calibrator is not fitted; call fit or fit_statistics first")

    def _check_membership(self, level: Any, name: str) -> tuple[Statistic, FloatArray]:
        # the statistic and the levels of `contains`, which the diagnostics check before they
        # simulate or evaluate the statistic
        self._check_fitted()
        levels = requested_levels(level, self.levels_)
        if isinstance(self._method, AtLevels):
            levels = check_levels(np.atleast_1d(levels), self._method.levels).reshape(levels.shape)
        return self._check_statistic(name), levels

    def _resolve(self) -> Settings:
        # at each fit, so that set_params and clone see the parameters as given
        # (scikit-learn's convention); the fit stores them only once it succeeds
        return resolve(
            statistic=self.statistic,
            method=self.method,
            levels=self.levels,
            estimator=self.estimator,
            nuisance=self.nuisance,
            nuisance_grid=self.nuisance_grid,
            random_state=self.random_state,
        )

    def _fit(
        self,
        settings: Settings,
        theta: FloatArray,
        inputs: Inputs,
        t: FloatArray,
        rng: np.random.Generator,
        atoms: Atoms | None,
    ) -> "Calibrator":
        # "max" calibrates on (θ, ν), "average" on θ alone
        grid = settings.nuisance_grid
        nuisance = np.empty((1, 0)) if grid is None else grid.points
        theta = theta[:, : inputs.dim + nuisance.shape[1]]
        extrapolation = Extrapolation.from_parameters(theta)
        # a fresh method, so that a fit that fails leaves a fitted calibrator as it was
        method = settings.method.fit(theta, t, rng)
        fitted = Fitted(
            method=method,
            statistic=settings.statistic,
            atoms=atoms,
            inputs=inputs,
            n=len(t),
            nuisance_points=nuisance,
            extrapolation=extrapolation,
            theta_keys=np.unique(row_keys(theta[:, : inputs.dim])),
        )
        misfit = check_pairs(fitted, theta, t, settings.levels, rng)
        # before any state is replaced, so that a warning raised as an error leaves the
        # calibrator as it was
        fitted.warn_budget(settings.levels)
        if misfit is not None:
            misfit.warn(fitted, self.estimator)
        self._fitted, self._misfit = fitted, misfit
        self.statistic_, self.method_ = settings.statistic, method.name
        self.levels_, self.n_calibration_ = settings.levels, len(t)
        self.n_features_in_, self.event_shape_ = inputs.columns, inputs.event_shape
        if inputs.names is not None:
            self.feature_names_in_ = np.array(inputs.names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_  # of an earlier fit, as scikit-learn does
        return self

    def _pvalues(
        self, x: Any, grid: Any, randomize: bool, rng: Any, batch_size: int | None, name: str
    ) -> PValues:
        check_randomize(randomize, self.method_)
        generator = as_rng("rng", rng)
        grid_object, x_array, t = self._statistic_on(x, grid, generator, batch_size, name)
        # one uniform draw per observation, after the statistic's, so that randomize=False
        # leaves the statistic's draws as they were
        u = generator.random(len(t)) if randomize else None
        draws = None if u is None else np.broadcast_to(u[:, None], t.shape)
        values = self._pvalues_at(t, grid_object.points, draws)
        return PValues._owned(values, grid_object, self._fitted.membership(x_array, batch_size, u))

    def _pvalues_at(
        self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None
    ) -> FloatArray:
        return self._fitted.pvalues(t, theta, u)

    def _at_pairs(
        self,
        statistic: Statistic,
        theta: Any,
        x: Any,
        randomize: bool,
        rng: Any,
        batch_size: int | None,
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        # θᵢ, λ(xᵢ; θᵢ) and the draws of a randomized test, after the checks of held-out pairs
        check_randomize(randomize, self.method_)
        theta_array = self._fitted.inputs.parameters(theta)
        x_array = self._fitted.inputs.observations(x)
        check_paired(theta_array, x_array)
        warn_reuse(self._fitted.shared(theta_array), len(theta_array))
        generator = as_rng("rng", rng)
        t = evaluate(statistic.paired, theta_array, x_array, batch_size, generator)
        # after the statistic's draws, so that randomize leaves the statistic as it is
        return theta_array, t, generator.random(len(theta_array)) if randomize else None

    def _contains(
        self,
        statistic: Statistic,
        theta: Any,
        x: Any,
        levels: FloatArray,
        randomize: bool,
        rng: Any,
        batch_size: int | None,
    ) -> tuple[FloatArray, FloatArray, BoolArray]:
        # θᵢ, λ(xᵢ; θᵢ) and whether θᵢ is in the set of xᵢ at each of the levels (k,), (n, k)
        if not isinstance(self._method, AtLevels):
            self._fitted.warn_budget(levels)
        theta_array, t, u = self._at_pairs(statistic, theta, x, randomize, rng, batch_size)
        return theta_array, t, self._fitted.accepts(t, theta_array, levels, u).T

    def _statistic_on(
        self, x: Any, grid: Any, rng: Any, batch_size: int | None, name: str
    ) -> tuple[Grid, Any, FloatArray]:
        # the grid, the observations and λ(xᵢ; θⱼ), (n, m), after the checks every inference shares
        statistic = self._check_statistic(name)
        if isinstance(x, Grid):
            raise TypeError(
                f"x is a grid; pass the grid before the observations, as {name}(grid, x)"
            )
        grid_object = self._fitted.inputs.grid(grid)
        x_array = self._fitted.inputs.observations(x)
        t = evaluate(statistic.grid, grid_object, x_array, batch_size, rng)
        return grid_object, x_array, t

    def _check_statistic(self, name: str) -> Statistic:
        if self.statistic_ is None:
            raise TypeError(
                f"{name} evaluates the statistic, and this calibrator has none; pass it to "
                "Calibrator(statistic) or set_params(statistic=...) before fitting"
            )
        return self.statistic_


def check_calibrator(value: Any, otherwise: str = "") -> None:
    # that a function got a fitted calibrator; `otherwise` ends the message for another method
    if not isinstance(value, Calibrator):
        found = isinstance(getattr(value, "best_estimator_", None), Calibrator)
        fix = "; pass its best_estimator_" if found else otherwise
        raise TypeError(f"calibrator must be a fitted Calibrator, got {type(value).__name__}{fix}")
    value._check_fitted()
