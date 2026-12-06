"""Calibration of a test statistic's critical values or p-values as functions of θ."""

import copy
import warnings
from typing import Any, cast

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.utils import gen_batches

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
    import_torch,
    miscoverage,
    read_only,
    take,
    user_stacklevel,
)
from fabulous.calibration import _methods
from fabulous.grid import Grid, _as_grid
from fabulous.results import ConfidenceSets, PValues, _above
from fabulous.statistics import Statistic, _no_nan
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
        if method != "auto" and method not in _methods.METHODS:
            names = ", ".join(["auto", *_methods.METHODS])
            raise ValueError(f"method must be one of {names}, got {method!r}")
        levels_array = None if levels is None else np.unique(as_levels("levels", levels))
        if method == "auto":
            method = "quantile" if levels_array is not None else "pvalue"
        if method == "quantile" and levels_array is None:
            raise ValueError('method="quantile" needs levels, the confidence levels to fit')
        self.statistic = _checked(statistic)
        self.method = method
        self.levels = levels_array
        self.estimator = estimator
        self.n_calibration: int | None = None
        # without levels, the budget warning and partition's α_min use α = 0.05 (§7.7, S8)
        self._levels = levels_array if levels_array is not None else np.array([_DEFAULT_LEVEL])
        self._method = _methods.METHODS[method](self._levels, estimator)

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
        keep = self._projects() or self._needs_atoms()
        observations = _distinct(x_array) if keep else None
        return self._fit(theta_array, t, fit_rng, observations)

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
            self.statistic = _checked(statistic)
        theta_array = as_parameters("theta", theta)
        t_array = as_float64("t", t)
        if t_array.shape != (len(theta_array),):
            raise ValueError(
                f"t must have shape ({len(theta_array)},), one value per row of theta, "
                f"got {t_array.shape}"
            )
        _no_nan(t_array, "pair {}")
        if self._projects():
            warnings.warn(
                "the statistic is discrete, but without the calibration observations the "
                "cutoffs cannot be projected onto its values and may lose an atom's "
                "probability; use fit(theta, x) instead",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
        return self._fit(theta_array, t_array, as_rng(rng), None)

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
        self._check_fitted()
        theta_array = as_parameters("theta", theta, dim=self._dim)
        levels = as_levels("level", level)
        values = self._method.critical_values(theta_array, np.atleast_1d(levels))
        self._warn_extrapolation(theta_array)
        if self._projects() and self._observations is not None:
            values = self._project(values, theta_array, self._observations)
        if np.isposinf(values).any():
            warnings.warn(
                f"the critical value is infinite at {np.isposinf(values).mean():.1%} of the "
                "parameter values and levels, so every value of the statistic is accepted "
                "there; a larger calibration set, or a lower level, gives a finite one",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
        return values[:, 0] if levels.ndim == 0 else values

    def pvalues(
        self,
        x: Any,
        grid: Any,
        *,
        randomize: bool = False,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> PValues:
        """The calibrated p-values p̂(xᵢ; θⱼ) = Ĝ(λ(xᵢ; θⱼ) ∣ θⱼ) on a grid.

        The statistic is evaluated once for every observation and grid point.

        Parameters
        ----------
        x : array_like or tensor, shape (n, *event_shape)
        grid : Grid or array_like, shape (m, p)
        randomize : bool, default False
            Whether to use the randomized p-value p = P̂(Λ > t ∣ θ) + U · P̂(Λ = t ∣ θ),
            with one uniform draw U per observation, shared by its grid points and
            levels; its sets cover exactly where ties or atoms make the default
            conservative (spec §7.2). Not for ``"quantile"``; with ``"pvalue"`` and a
            discrete statistic, the atoms are the statistic's values on the calibration
            observations, so the calibrator must come from `fit`.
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
            For ``"quantile"``, which gives critical values at its fitted levels only.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(2000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(fab.LogPosterior(model.posterior), method="conformal")
        >>> calibrator = calibrator.fit(theta, x, rng=2)
        >>> calibrator.pvalues(x[:3], fab.Grid.regular([-4, 4], 81)).values.shape
        (3, 81)
        """
        if self.method == "quantile":
            raise TypeError(_methods.QUANTILE_PVALUES)
        return self._pvalues(x, grid, randomize, rng, batch_size, "pvalues")

    def confidence_sets(
        self,
        x: Any,
        grid: Any,
        level: Any,
        *,
        randomize: bool = False,
        rng: np.random.Generator | int | None = None,
        batch_size: int | None = None,
    ) -> ConfidenceSets:
        """The confidence sets R_α(xᵢ) on a grid, at one or several levels 1 − α.

        A grid point θⱼ is in the set when λ(xᵢ; θⱼ) ≤ ĉ_α(θⱼ) for ``"quantile"``, and
        when p̂(xᵢ; θⱼ) > α for the other methods, whose sets keep their `PValues`. The
        statistic is evaluated once for all levels, so the sets of several levels are
        nested.

        Parameters
        ----------
        x : array_like or tensor, shape (n, *event_shape)
        grid : Grid or array_like, shape (m, p)
        level : float or sequence of float
            Confidence levels in (0, 1); for ``"quantile"``, among the fitted levels.
        randomize : bool, default False
            Whether to use the randomized p-value p = P̂(Λ > t ∣ θ) + U · P̂(Λ = t ∣ θ),
            with one uniform draw U per observation, shared by its grid points and
            levels; its sets cover exactly where ties or atoms make the default
            conservative (spec §7.2). Not for ``"quantile"``; with ``"pvalue"`` and a
            discrete statistic, the atoms are the statistic's values on the calibration
            observations, so the calibrator must come from `fit`.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic and of U.
        batch_size : int, optional
            Passed to `Statistic.grid`.

        Returns
        -------
        ConfidenceSets
            With ``mask`` of shape (n, k, m), k the number of levels.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(2000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(fab.Waldo(model.posterior), levels=0.9)
        >>> calibrator = calibrator.fit(theta, x, rng=2)
        >>> sets = calibrator.confidence_sets([[0.0]], fab.Grid.regular([-4, 4], 161), 0.9)
        >>> sets.mask.shape
        (1, 1, 161)
        """
        levels = np.atleast_1d(as_levels("level", level)).copy()
        if self.method != "quantile":
            return self._pvalues(x, grid, randomize, rng, batch_size, "confidence_sets").sets(
                levels
            )
        if randomize:
            raise TypeError(
                'randomize needs p-values, which a "quantile" calibrator does not give; use '
                'method="pvalue", "conformal" or "partition"'
            )
        # before the statistic, which may take long, is evaluated
        self._check_fitted()
        cast(_methods.Quantile, self._method).check_levels(levels)
        grid_object, t = self._statistic_on(x, grid, rng, batch_size, "confidence_sets")
        return ConfidenceSets._trusted(
            self._accepts(t, grid_object.points, levels, None),
            grid_object,
            levels,
            None,
            self._membership(x, batch_size, None),
        )

    def __repr__(self) -> str:
        fitted = "unfitted" if self.n_calibration is None else f"n={self.n_calibration}"
        return f"Calibrator(method={self.method!r}, {fitted})"

    def _check_fitted(self) -> None:
        if self.n_calibration is None:
            raise RuntimeError("the calibrator is not fitted; call fit or fit_statistics first")

    def _pvalues(
        self, x: Any, grid: Any, randomize: bool, rng: Any, batch_size: int | None, name: str
    ) -> PValues:
        self._check_fitted()
        if randomize and self._needs_atoms() and self._observations is None:
            raise ValueError(
                'randomize with method "pvalue" and a discrete statistic needs the '
                "calibration observations, whose values of the statistic are its atoms; "
                "calibrate with fit, not fit_statistics"
            )
        generator = as_rng(rng)
        grid_object, t = self._statistic_on(x, grid, generator, batch_size, name)
        # one uniform draw per observation, after the statistic's, so that randomize=False
        # leaves the statistic's draws as they were
        u = generator.random(len(t)) if randomize else None
        draws = None if u is None else np.broadcast_to(u[:, None], t.shape)
        pvalues = PValues(self._pvalues_at(t, grid_object.points, draws), grid_object)
        pvalues._membership = self._membership(x, batch_size, u)
        return pvalues

    def _membership(self, x: Any, batch_size: int | None, u: FloatArray | None) -> "_Membership":
        # a snapshot: a refit replaces the calibrator's fitted attributes, and the
        # caller may reuse the buffer of x, neither of which may change these sets
        x = as_observations("x", x)
        owned = x.detach().clone() if from_package(x, "torch") else read_only(np.array(x))
        return _Membership(copy.copy(self), owned, batch_size, u)

    def _pvalues_at(
        self, t: FloatArray, theta: FloatArray, u: FloatArray | None = None
    ) -> FloatArray:
        # p̂ of t (..., N) at θ (N, p), each θ shared by the leading axes; with uniform
        # draws u (..., N), the randomized p = P(Λ > t) + u · P(Λ = t) (spec §7.2). In
        # blocks of rows, so that the tiled θ stays bounded as the statistic's evaluation
        rows = t.reshape(-1, len(theta))
        draws = None if u is None else u.reshape(rows.shape)
        values = np.empty_like(rows)
        for block in gen_batches(len(rows), max(1, _BLOCK_ENTRIES // len(theta))):
            pairs = rows[block]
            tiled = np.tile(theta, (len(pairs), 1))
            p = self._method.pvalues(pairs.ravel(), tiled)
            if draws is not None:
                beyond = self._strict_pvalues(pairs, theta, tiled)
                p = beyond + draws[block].ravel() * (p - beyond)
            values[block] = p.reshape(pairs.shape)
        self._warn_extrapolation(theta)
        return values.reshape(t.shape)

    def _strict_pvalues(self, t: FloatArray, theta: FloatArray, tiled: FloatArray) -> FloatArray:
        # P̂(Λ > t ∣ θ) for t (r, N) at θ (N, p), flattened: the conformal methods count;
        # Ĝ(t) = P̂(Λ ≥ t) of "pvalue" is taken at the statistic's next atom above t,
        # and equals P̂(Λ > t) for a continuous statistic, which has no atoms
        if self.method != "pvalue":
            conformal = cast(_methods.Conformal | _methods.Partition, self._method)
            return conformal.pvalues(t.ravel(), tiled, strict=True)
        if not self._needs_atoms():
            return self._method.pvalues(t.ravel(), tiled)
        return self._method.pvalues(self._next_atoms(t, theta).ravel(), tiled)

    def _next_atoms(self, t: FloatArray, theta: FloatArray) -> FloatArray:
        # for t (r, N) at θ (N, p), the smallest λ(xⱼ; θ) > t over the distinct
        # calibration observations, +inf above them all (whose p-value is 0); θ in
        # blocks, so that the (distinct, r, θ) comparison stays bounded
        statistic = cast(Statistic, self.statistic)
        observations = self._observations
        upper = np.empty_like(t)
        block = max(1, _BLOCK_ENTRIES // (len(observations) * len(t)))
        for columns in gen_batches(len(theta), block):
            atoms = statistic.grid(observations, theta[columns])[:, None, :]
            above = np.where(atoms > t[None, :, columns], atoms, np.inf)
            upper[:, columns] = above.min(axis=0)
        return upper

    def _needs_atoms(self) -> bool:
        return self.method == "pvalue" and self.statistic is not None and self.statistic.discrete

    def _accepts(
        self, t: FloatArray, theta: FloatArray, levels: FloatArray, u: FloatArray | None
    ) -> BoolArray:
        # λ ≤ ĉ_α(θ) or p̂ > α for t (..., N) at θ (N, p), randomized with draws u
        # (..., N) or None: shape (..., k, N)
        if self.method != "quantile":
            return _above(self._pvalues_at(t, theta, u), levels)
        return np.asarray(t[..., None, :] <= self.critical_values(theta, levels).T)

    def _statistic_on(
        self, x: Any, grid: Any, rng: Any, batch_size: int | None, name: str
    ) -> tuple[Grid, FloatArray]:
        # λ(xᵢ; θⱼ), (n, m), after the checks every inference shares
        self._check_fitted()
        if self.statistic is None:
            raise TypeError(
                f"{name} evaluates the statistic, and this calibrator has none; pass it to "
                "fit_statistics(theta, t, statistic=...)"
            )
        grid_object = _as_grid("grid", grid)
        if grid_object.dim != self._dim:
            raise ValueError(
                f"grid must have {self._dim} parameters, as in the calibration, "
                f"got {grid_object.dim}"
            )
        t = self.statistic.grid(x, grid_object, batch_size=batch_size, rng=rng)
        return grid_object, t

    def _projects(self) -> bool:
        return self.method == "quantile" and self.statistic is not None and self.statistic.discrete

    def _fit(
        self, theta: FloatArray, t: FloatArray, rng: np.random.Generator, observations: Any
    ) -> "Calibrator":
        scaler = StandardScaler().fit(theta)
        distinct = np.unique(scaler.transform(theta), axis=0)
        if len(distinct) < 2:
            raise ValueError(
                f"theta must hold at least two distinct parameter values, got {len(distinct)}"
            )
        # a fresh method, so that a fit that fails leaves a fitted calibrator as it was
        method = type(self._method)(self._levels, self.estimator).fit(theta, t, rng)
        neighbors = NearestNeighbors(n_neighbors=1).fit(distinct)
        # kneighbors without points leaves each calibration point out of its own neighbors
        distances = neighbors.kneighbors()[0][:, 0]
        dim = theta.shape[1]
        stretch = 2 * (np.log(_FALSE_ALARM) / np.log(1 - _EXTRAPOLATION_QUANTILE)) ** (1 / dim)
        self._method, self._scaler, self._neighbors = method, scaler, neighbors
        self._reach = float(np.quantile(distances, _EXTRAPOLATION_QUANTILE) * stretch)
        self._observations, self._dim, self.n_calibration = observations, dim, len(t)
        self._warn_budget(len(t))
        return self

    def _warn_budget(self, n: int) -> None:
        # n · α / m < 20: fewer than 20 calibration points beyond the cutoff in each of
        # the m neighborhoods, where the local coverage error's standard deviation exceeds
        # about α/4.5 (spec §7.7, S9); checked at the smallest α
        m = self._method.neighborhoods(self._dim)
        level = float(self._levels.max())
        needed = int(np.ceil(_BEYOND_CUTOFF * m / miscoverage(level)))
        if n < needed:
            warnings.warn(
                f"{n} calibration pairs are few for level {level:g} with {m} "
                f"neighborhood{'s' if m > 1 else ''}: about {needed} would give 20 pairs "
                "beyond the cutoff in each, and the local coverage error grows as the "
                "number shrinks",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )

    def _warn_extrapolation(self, theta: FloatArray) -> None:
        distances = self._neighbors.kneighbors(self._scaler.transform(theta))[0][:, 0]
        far = distances > self._reach
        if far.any():
            warnings.warn(
                f"{far.sum()} of {len(theta)} parameter values lie in a gap of the "
                "calibration parameters or outside them, so the calibration extrapolates "
                "there; simulate calibration pairs that cover them",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )

    def _project(self, values: FloatArray, theta: FloatArray, observations: Any) -> FloatArray:
        # each cutoff moves up to the smallest value of λ(xᵢ; θ) at least as large, over
        # the distinct calibration observations: the cutoffs a non-randomized test can
        # use (spec §7.2, S15); a cutoff above all of them accepts the same observations.
        # θ in blocks, so that the (distinct, θ, level) comparison stays bounded
        statistic = cast(Statistic, self.statistic)
        n_distinct = len(observations)
        projected = np.empty_like(values)
        block = max(1, _BLOCK_ENTRIES // (n_distinct * values.shape[1]))
        for rows in gen_batches(len(theta), block):
            atoms = statistic.grid(observations, theta[rows])[:, :, None]
            cutoffs = values[rows]
            upper = np.where(atoms >= cutoffs, atoms, np.inf).min(axis=0)
            projected[rows] = np.where(np.isfinite(upper), upper, cutoffs)
        return projected


def _checked(statistic: Any) -> Statistic | None:
    if statistic is not None and not isinstance(statistic, Statistic):
        raise TypeError(f"statistic must be a fab.Statistic, got {type(statistic).__name__}")
    return statistic


def _distinct(x: Any) -> Any:
    if from_package(x, "torch"):
        return import_torch().unique(x, dim=0)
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

    def __call__(self, theta: FloatArray, levels: FloatArray, rng: Any) -> BoolArray:
        statistic = cast(Statistic, self.calibrator.statistic)
        t = statistic.paired(self.x, theta, batch_size=self.batch_size, rng=rng)
        return self.calibrator._accepts(t, theta, levels, self.u).T
