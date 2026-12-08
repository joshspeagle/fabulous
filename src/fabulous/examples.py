"""Models with exact answers, shared by the tests and the tutorials."""

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Generic, TypeVar

import numpy as np
from scipy import special, stats
from sklearn.utils import gen_batches

from fabulous._arrays import (
    FloatArray,
    as_levels,
    as_parameters,
    as_rng,
    check_paired,
    positive_int,
    squared_norm,
    with_nuisance,
)
from fabulous.grid import Grid, _as_grid
from fabulous.results import ConfidenceSets
from fabulous.statistics import Statistic

__all__ = ["Counting", "GaussianMean", "Heteroscedastic", "OnOff"]

# confidence_sets evaluates the statistic on blocks of about this many pairs, so that each
# float64 temporary stays near 32 MB
_BLOCK = 2**22
_StatisticAndLaw = tuple[
    Callable[[FloatArray, FloatArray], FloatArray], Callable[[FloatArray], Any]
]


_T = TypeVar("_T")


class _Named(Generic[_T]):
    # a model with statistics chosen by name, the first being the default; its statistics
    # take values in a discrete set at each θ when its observations are counts
    _statistics: dict[str, _T]
    _discrete = False
    evaluate: Callable[..., FloatArray]

    @property
    def statistic_names(self) -> tuple[str, ...]:
        """The statistics the example computes; the first is the default."""
        return tuple(self._statistics)

    def statistic(self, name: str | None = None) -> Statistic:
        """The statistic `evaluate` computes, as a `fab.Statistic` to calibrate.

        Parameters
        ----------
        name : str, optional
            One of `statistic_names`; the first by default.

        Returns
        -------
        Statistic
            λ(x; θ) = ``evaluate(theta, x, statistic=name)``, with ``discrete=True``
            when the example's observations are counts.

        Examples
        --------
        >>> from fabulous.examples import Counting
        >>> statistic = Counting().statistic()
        >>> statistic.discrete
        True
        >>> statistic.paired([[1.0]], [[3.0]]).round(3)  # θ = 1, n = 3
        array([0.935])
        """
        evaluate = functools.partial(self.evaluate, statistic=self._name(name))
        return Statistic(evaluate, discrete=self._discrete)

    def _name(self, statistic: str | None) -> str:
        name = self.statistic_names[0] if statistic is None else statistic
        if name not in self._statistics:
            raise ValueError(f"statistic must be one of {self.statistic_names}, got {name!r}")
        return name

    def _statistic(self, statistic: str | None) -> _T:
        return self._statistics[self._name(statistic)]


class _Example(_Named[_StatisticAndLaw], ABC):
    # A subclass sets theta_dim, prior and _statistics, which maps each statistic's name
    # to a pair (the statistic, its law at θ of shape (n, p)). A statistic takes x and θ
    # of broadcastable shapes (..., *event_shape) and (..., p) and returns shape (...).

    theta_dim: int
    prior: Any
    _statistics: dict[str, _StatisticAndLaw]

    @abstractmethod
    def simulate(
        self, theta: Any, *, rng: np.random.Generator | int | None = None
    ) -> FloatArray: ...

    def evaluate(self, theta: Any, x: Any, *, statistic: str | None = None) -> FloatArray:
        """The statistic λ(xᵢ; θᵢ), paired, computed exactly.

        Parameters
        ----------
        theta : array_like, shape (n, p)
            Parameter values, one per observation.
        x : array_like, shape (n, *event_shape)
            Observations, as `simulate` returns them.
        statistic : str, optional
            One of `statistic_names`; the first by default.

        Returns
        -------
        ndarray, shape (n,)
            λ(xᵢ; θᵢ), oriented so that larger means less agreement.

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> GaussianMean(1, prior_scale=1.0).evaluate([[0.5]], [[1.0]])
        array([0.])
        """
        function, _ = self._statistic(statistic)
        x_array = self._observations(x)
        theta_array = self._parameters(theta)
        check_paired(theta_array, x_array)
        return function(x_array, theta_array)

    def law(self, theta: Any, *, statistic: str | None = None) -> Any:
        """The exact law of Λ_θ = λ(X; θ), X ~ F_θ, at each θ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        statistic : str, optional
            One of `statistic_names`; the first by default.

        Returns
        -------
        law
            An object with, for t of shape (n,) paired with θ:

            * ``cdf(t)``: P(Λ_θᵢ ≤ tᵢ), shape (n,); the coverage at θᵢ of a set with
              cutoff tᵢ;
            * ``sf(t)``: G(tᵢ ∣ θᵢ) = P(Λ_θᵢ ≥ tᵢ), shape (n,); the exact p-value;
            * ``ppf(level)``: c_α(θᵢ) = inf{t : P(Λ_θᵢ ≤ t) ≥ 1 − α}, shape (n,) for one
              level or (n, k) for k levels;
            * for `Counting`, ``support`` and ``pmf``, shape (n, k): the values of the
              statistic, sorted, and their probabilities.

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> law = GaussianMean(1).law([[0.0], [1.0]])
        >>> law.ppf([0.68, 0.95]).shape
        (2, 2)
        >>> law.sf(law.ppf(0.9)).round(6)
        array([0.1, 0.1])
        """
        _, law = self._statistic(statistic)
        return law(self._parameters(theta))

    def critical_value(self, theta: Any, level: Any, *, statistic: str | None = None) -> FloatArray:
        """The exact critical value c_α(θ) = inf{t : P(Λ_θ ≤ t) ≥ 1 − α} at each θ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        level : float or sequence of float
            Confidence levels 1 − α, in (0, 1).
        statistic : str, optional

        Returns
        -------
        ndarray, shape (n,) for one level or (n, k) for k levels

        Examples
        --------
        >>> from fabulous.examples import Heteroscedastic
        >>> Heteroscedastic(1).critical_value([[0.0]], 0.95).round(4)  # 0.3² × 3.8415
        array([0.3457])
        """
        return np.asarray(self.law(theta, statistic=statistic).ppf(level), dtype=np.float64)

    def confidence_sets(
        self, grid: Grid, x: Any, level: Any, *, statistic: str | None = None
    ) -> ConfidenceSets:
        """The exact Neyman sets {θⱼ : λ(xᵢ; θⱼ) ≤ c_α(θⱼ)} on a grid.

        Parameters
        ----------
        grid : Grid
            m points of dimension ``theta_dim``.
        x : array_like, shape (n, *event_shape)
        level : float or sequence of float
            Confidence levels 1 − α.
        statistic : str, optional

        Returns
        -------
        ConfidenceSets
            Masks of shape (n, k, m) for k levels, as `Calibrator.confidence_sets` returns.
            They decide membership on the grid only, so their ``contains`` raises.

        Warns
        -----
        GridWarning
            As `ConfidenceSets` does.

        Notes
        -----
        Costs n · m evaluations of the statistic, made in blocks of about four million
        pairs, after the law at all m grid points.

        Examples
        --------
        >>> import numpy as np
        >>> import fabulous as fab
        >>> from fabulous.examples import Counting
        >>> model = Counting(signal=1.0, background=0.0, theta_max=5.0)
        >>> grid = fab.Grid.regular([0, 5], n=5001, support=[0, np.inf])  # θ ≥ 0
        >>> sets = model.confidence_sets(grid, [[0.0]], 0.9)
        >>> round(float(sets.points(0, 0.9).max()), 3)  # Feldman and Cousins (1998): 2.44
        2.435
        """
        if not isinstance(grid, Grid) or grid.dim != self.theta_dim:
            raise TypeError(f"grid must be a Grid of dimension {self.theta_dim}, got {grid!r}")
        function, _ = self._statistic(statistic)
        levels = np.atleast_1d(as_levels("level", level)).copy()
        cutoffs = self.critical_value(grid.points, levels, statistic=statistic)  # (m, k)
        x_array = self._observations(x)
        n, m = len(x_array), len(grid)
        mask = np.empty((n, len(levels), m), dtype=bool)
        theta = grid.points[None]
        for rows in gen_batches(n, max(1, _BLOCK // m)):
            values = function(x_array[rows, None], theta)  # (rows, m)
            mask[rows] = values[:, None, :] <= cutoffs.T[None]
        return ConfidenceSets._trusted(mask, grid, levels, None, None)

    def _parameters(self, theta: Any) -> FloatArray:
        return as_parameters("theta", theta, dim=self.theta_dim)

    def _observations(self, x: Any) -> FloatArray:
        # every example observes one point of the same dimension as θ
        return as_parameters("x", x, dim=self.theta_dim)


class GaussianMean(_Example):
    """The mean of a Gaussian with known variance, under a conjugate Gaussian prior.

    X ∣ θ ~ N(θ, σ²I) in p dimensions, with prior θ ~ N(0, τ²I). The posterior is
    N(kx, vI) with shrinkage k = τ²/(τ² + σ²) and variance v = kσ². With its exact
    moments, the Waldo statistic is λ = ‖kx − θ‖²/v (the Waldo statistic built from
    ``posterior.mean`` and ``posterior.cov``) and the log-posterior
    statistic is λ = −log π(θ ∣ x) = (p/2) log(2πv) + ‖kx − θ‖²/(2v). Since
    kX − θ ~ N((k − 1)θ, k²σ²I), both are affine in a noncentral χ² with p degrees of
    freedom and noncentrality (1 − k)²‖θ‖²/(k²σ²):

        Λ_θ(waldo) ~ k · χ²_p(nc),    Λ_θ(log_posterior) ~ (p/2) log(2πv) + (k/2) · χ²_p(nc).

    Parameters
    ----------
    dim : int
        The number of parameters p.
    sigma : float
        The noise standard deviation σ.
    prior_scale : float
        The prior standard deviation τ.

    Attributes
    ----------
    theta_dim : int
    prior
        The prior N(0, τ²I), with ``log_prob(theta)`` and ``sample(m, *, rng)``.
    posterior
        The exact posterior, with ``log_prob(theta, x)``,
        ``sample(n, x, *, rng)``, ``mean(x)`` and ``cov(x)`` (diagonal, shape (n, p)).

    Examples
    --------
    >>> from fabulous.examples import GaussianMean
    >>> model = GaussianMean(2, sigma=1.0, prior_scale=1.0)
    >>> x = model.simulate([[0.0, 0.0]], rng=0)
    >>> model.posterior.sample(3, x, rng=0).shape
    (1, 3, 2)
    >>> model.statistic_names
    ('waldo', 'log_posterior')
    """

    def __init__(self, dim: int = 1, *, sigma: float = 1.0, prior_scale: float = 2.0):
        self.theta_dim = positive_int("dim", dim)
        self.sigma = _positive("sigma", sigma)
        self.prior_scale = _positive("prior_scale", prior_scale)
        self.shrinkage = self.prior_scale**2 / (self.prior_scale**2 + self.sigma**2)
        self.variance = self.shrinkage * self.sigma**2
        self.prior = _NormalPrior(self.theta_dim, self.prior_scale)
        self.posterior = self.misspecified_posterior(shift=0.0, widen=1.0)
        self._statistics = {
            "waldo": (self._waldo, self._waldo_law),
            "log_posterior": (self._log_posterior, self._log_posterior_law),
        }

    def misspecified_posterior(self, *, shift: float = 1.0, widen: float = 0.5) -> Any:
        """A deliberately wrong posterior: N(kx + shift·√v, (widen²·v) I).

        The exact posterior moved by ``shift`` posterior standard deviations along every
        axis, with its standard deviation multiplied by ``widen``. The default is biased
        and twice too narrow, the overconfidence of a poorly trained neural posterior:
        confidence sets built from it with a calibrated statistic still cover, while its
        credible regions under-cover at every θ, worst far from the prior's mean.

        Parameters
        ----------
        shift : float
            The offset of the mean, in posterior standard deviations.
        widen : float
            The factor applied to the posterior standard deviation, positive; below 1
            the posterior is too narrow.

        Returns
        -------
        posterior
            With the methods of `posterior`.

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> model = GaussianMean(1, prior_scale=1.0)
        >>> model.misspecified_posterior().mean([[2.0]]).round(4)  # 0.5·2 + √0.5
        array([[1.7071]])
        """
        scale = np.sqrt(self.variance)
        offset = _finite("shift", shift) * scale
        return _GaussianPosterior(
            self.theta_dim, self.shrinkage, offset, _positive("widen", widen) * scale
        )

    def simulate(self, theta: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        """Draw one observation x ~ N(θᵢ, σ²I) at each θᵢ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        rng : numpy.random.Generator, int or None, optional

        Returns
        -------
        ndarray, shape (n, p)

        Examples
        --------
        >>> from fabulous.examples import GaussianMean
        >>> GaussianMean(2).simulate([[0.0, 0.0], [1.0, 1.0]], rng=0).shape
        (2, 2)
        """
        theta_array = self._parameters(theta)
        return as_rng("rng", rng).normal(theta_array, self.sigma)

    def _waldo(self, x: FloatArray, theta: FloatArray) -> FloatArray:
        return squared_norm(self.shrinkage * x - theta) / self.variance

    def _log_posterior(self, x: FloatArray, theta: FloatArray) -> FloatArray:
        constant = 0.5 * self.theta_dim * float(np.log(2 * np.pi * self.variance))
        return constant + 0.5 * self._waldo(x, theta)

    def _noncentral(self, theta: FloatArray, scale: float, loc: float = 0.0) -> "_ContinuousLaw":
        nc = (1 - self.shrinkage) ** 2 * squared_norm(theta) / (self.shrinkage * self.sigma) ** 2
        return _ContinuousLaw(stats.ncx2(self.theta_dim, nc, loc=loc, scale=scale))

    def _waldo_law(self, theta: FloatArray) -> "_ContinuousLaw":
        return self._noncentral(theta, scale=self.shrinkage)

    def _log_posterior_law(self, theta: FloatArray) -> "_ContinuousLaw":
        loc = 0.5 * self.theta_dim * np.log(2 * np.pi * self.variance)
        return self._noncentral(theta, scale=self.shrinkage / 2, loc=loc)


class Heteroscedastic(_Example):
    """A Gaussian whose noise grows with |θ|, so the law of the statistic varies strongly.

    X ∣ θ ~ N(θ, diag σ(θ)²) with σ(θ) = 0.3 + 0.2|θ| on each axis, θ uniform on
    [−5, 5]^p, and the statistic λ(x; θ) = ‖x − θ‖². Under θ it is the weighted sum
    Σₖ wₖ Zₖ² of independent squared standard normals, wₖ = σₖ(θ)². For p = 1 that is a
    scaled χ²₁. For p = 2, with w₁ ≥ w₂ and a = √(t/w₁),

        P(Λ_θ ≤ t) = ∫_{−π/2}^{π/2} φ(a sin u) erf(√(t/(2w₂)) cos u) a cos u du,

    whose integrand is smooth, so 64-point Gauss–Legendre quadrature computes it to
    about 1e-13 at the levels used here (t/w₁ ≤ 14). The critical value solves
    P(Λ_θ ≤ t) = 1 − α by safeguarded Newton steps on the density
    exp(−t/(2w₁)) I₀ₑ(t(1/w₂ − 1/w₁)/4) / (2√(w₁w₂)), to a relative precision of 1e-12.

    Parameters
    ----------
    dim : int
        The number of parameters p, 1 or 2.

    Attributes
    ----------
    theta_dim : int
    prior
        The uniform prior on [−5, 5]^p, with ``log_prob(theta)`` and ``sample(m, *, rng)``.

    Examples
    --------
    >>> from fabulous.examples import Heteroscedastic
    >>> model = Heteroscedastic(2)
    >>> model.critical_value([[0.0, 0.0], [3.0, -1.0]], 0.9).round(3)
    array([0.414, 2.524])
    """

    def __init__(self, dim: int = 1):
        if positive_int("dim", dim) not in (1, 2):
            raise ValueError(f"dim must be 1 or 2, got {dim!r}")
        self.theta_dim = dim
        self.prior = _UniformPrior(np.full(dim, -5.0), np.full(dim, 5.0))
        self._statistics = {"distance": (_squared_distance, self._law)}

    def simulate(self, theta: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        """Draw one observation x ~ N(θᵢ, diag σ(θᵢ)²) at each θᵢ.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        rng : numpy.random.Generator, int or None, optional

        Returns
        -------
        ndarray, shape (n, p)

        Examples
        --------
        >>> from fabulous.examples import Heteroscedastic
        >>> Heteroscedastic(1).simulate([[0.0], [1.0]], rng=0).shape
        (2, 1)
        """
        theta_array = self._parameters(theta)
        return as_rng("rng", rng).normal(theta_array, _noise_scale(theta_array))

    def _law(self, theta: FloatArray) -> Any:
        weights = _noise_scale(theta) ** 2
        if self.theta_dim == 1:
            return _ContinuousLaw(stats.chi2(1, scale=weights[:, 0]))
        return _WeightedChiSquare2(weights.max(axis=1), weights.min(axis=1))


class Counting(_Example):
    """A Poisson count with known background: a discrete statistic with exact cutoffs.

    X ∣ θ ~ Poisson(b + sθ) with θ ≥ 0, θ uniform on [0, θ_max], and the likelihood-ratio
    statistic λ(x; θ) = 2[ℓ(θ̂) − ℓ(θ)], with ℓ(θ) = x log μ(θ) − μ(θ), μ(θ) = b + sθ and
    the bounded maximum likelihood θ̂ = max(0, (x − b)/s). Its law under θ is computed
    by summing Poisson probabilities over x = 0, 1, …, up to a count whose upper tail
    probability is below 1e-15. The Neyman sets of this statistic are the unified intervals
    of Feldman and Cousins (1998) before their adjustment: their tables lengthen some
    intervals so that the upper limit never increases with the background (their
    Sec. IV.B), and so can be wider at small x.

    Parameters
    ----------
    signal : float
        The signal scale s > 0.
    background : float
        The background mean b ≥ 0.
    theta_max : float
        The upper end of the prior's support.

    Attributes
    ----------
    theta_dim : int
        Always 1.
    prior
        The uniform prior on [0, θ_max], with ``log_prob(theta)`` and ``sample(m, *, rng)``.

    Examples
    --------
    >>> from fabulous.examples import Counting
    >>> model = Counting(signal=4.0, background=1.0)
    >>> law = model.law([[0.0], [1.0]])
    >>> law.support.shape == law.pmf.shape
    True
    """

    _discrete = True

    def __init__(self, *, signal: float = 4.0, background: float = 1.0, theta_max: float = 5.0):
        self.signal = _positive("signal", signal)
        self.background = _positive("background", background, allow_zero=True)
        self.theta_max = _positive("theta_max", theta_max)
        self.theta_dim = 1
        self.prior = _UniformPrior(np.zeros(1), np.full(1, self.theta_max))
        self._statistics = {"likelihood_ratio": (self._likelihood_ratio, self._law)}

    def simulate(self, theta: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        """Draw one count x ~ Poisson(b + sθᵢ) at each θᵢ.

        Parameters
        ----------
        theta : array_like, shape (n, 1)
            Values of θ ≥ 0.
        rng : numpy.random.Generator, int or None, optional

        Returns
        -------
        ndarray, shape (n, 1)
            The counts, as float64.

        Examples
        --------
        >>> from fabulous.examples import Counting
        >>> Counting().simulate([[0.0], [1.0], [2.0]], rng=0).shape
        (3, 1)
        """
        mean = self._mean(self._parameters(theta))
        return as_rng("rng", rng).poisson(mean).astype(np.float64)

    def _observations(self, x: Any) -> FloatArray:
        return _counts(super()._observations(x))

    def _mean(self, theta: FloatArray) -> FloatArray:
        if (theta < 0).any():
            raise ValueError("theta must be nonnegative for Counting")
        return self.background + self.signal * theta

    def _likelihood_ratio(self, x: FloatArray, theta: FloatArray) -> FloatArray:
        return _poisson_ratio(x[..., 0], self._mean(theta)[..., 0], self.background)

    def _law(self, theta: FloatArray) -> "_DiscreteLaw":
        mean = self._mean(theta)
        counts = np.arange(int(stats.poisson(mean.max()).isf(1e-15)) + 2, dtype=np.float64)
        values = self._likelihood_ratio(counts[None, :, None], theta[:, None, :])  # (n, k)
        return _DiscreteLaw(values, stats.poisson(mean).pmf(counts[None, :]))


class OnOff(_Named[Callable[[FloatArray, FloatArray], FloatArray]]):
    """The on-off counting experiment: a signal θ measured over a background of unknown rate ν.

    The model of Dalmasso et al. (2024), after Li and Ma (1983): a count in the signal
    region and one in a control region of relative exposure τ,

        N_on ∣ θ, ν ~ Poisson(νb + θs),   N_off ∣ ν ~ Poisson(ντb),

    with θ ∈ [0, θ_max] the parameter of interest and ν the nuisance, a background scale
    around its nominal value 1. Its statistics depend on x and θ only:

    * ``"profile_likelihood_ratio"``: 2[ℓ(θ̂, ν̂) − ℓ(θ, ν̂(θ))], with ℓ the joint
      log-likelihood, (θ̂, ν̂) its maximum over θ ≥ 0, ν > 0 and ν̂(θ) the root of the
      quadratic score equation in ν; its law depends on ν only weakly;
    * ``"fixed_background"``: the likelihood ratio of N_on alone with ν fixed at 1,
      2[ℓ_on(max(b, n)) − ℓ_on(b + θs)], whose law moves strongly with ν; the case where
      the nuisance strategy decides validity.

    Exact laws are finite sums of Poisson probabilities over the two counts, each from
    the smallest count to the largest whose tail probability, at any of the given
    parameters, exceeds 1e-15, as for `Counting`: the probability left out is below
    4e-15, far below any coverage tolerance.

    Parameters
    ----------
    signal : float
        The signal scale s > 0.
    background : float
        The nominal background mean b > 0 in the signal region.
    tau : float
        The control region's exposure relative to the signal region's, τ > 0.
    theta_max : float
        The upper end of θ's range.
    nuisance_range : (float, float)
        The range of ν, 0 < low < high.

    Attributes
    ----------
    theta_dim, nuisance_dim : int
        Always 1 and 1.
    prior
        The uniform proposal on [0, θ_max] × ``nuisance_range`` for the parameters
        (θ, ν), with ``log_prob(parameters)`` and ``sample(m, *, rng)``.

    Examples
    --------
    >>> from fabulous.examples import OnOff
    >>> model = OnOff()
    >>> parameters = model.prior.sample(3, rng=0)
    >>> x = model.simulate(parameters, rng=1)
    >>> model.evaluate(parameters[:, :1], x).shape
    (3,)
    """

    _discrete = True

    def __init__(
        self,
        *,
        signal: float = 15.0,
        background: float = 70.0,
        tau: float = 1.0,
        theta_max: float = 5.0,
        nuisance_range: tuple[float, float] = (0.6, 1.4),
    ):
        self.signal = _positive("signal", signal)
        self.background = _positive("background", background)
        self.tau = _positive("tau", tau)
        self.theta_max = _positive("theta_max", theta_max)
        bounds = np.asarray(nuisance_range, dtype=object)
        if bounds.shape != (2,):
            raise ValueError(f"nuisance_range must be a pair (low, high), got {nuisance_range!r}")
        low, high = (_positive("nuisance_range", value) for value in bounds)
        if not low < high:
            raise ValueError(f"nuisance_range must be increasing, got {nuisance_range!r}")
        self.nuisance_range = (low, high)
        self.theta_dim, self.nuisance_dim = 1, 1
        self.prior = _UniformPrior(np.array([0.0, low]), np.array([self.theta_max, high]))
        self._statistics = {
            "profile_likelihood_ratio": self._profile,
            "fixed_background": self._fixed_background,
        }

    def simulate(
        self, parameters: Any, *, rng: np.random.Generator | int | None = None
    ) -> FloatArray:
        """Draw the counts (N_on, N_off) at each (θᵢ, νᵢ).

        Parameters
        ----------
        parameters : array_like, shape (n, 2)
            The values (θ, ν), θ ≥ 0 and ν > 0.
        rng : numpy.random.Generator, int or None, optional

        Returns
        -------
        ndarray, shape (n, 2)
            The counts, as float64.

        Examples
        --------
        >>> from fabulous.examples import OnOff
        >>> OnOff().simulate([[0.0, 1.0], [2.0, 1.0]], rng=0).shape
        (2, 2)
        """
        return (
            as_rng("rng", rng).poisson(self._means(self._parameters(parameters))).astype(np.float64)
        )

    def evaluate(self, theta: Any, x: Any, *, statistic: str | None = None) -> FloatArray:
        """The statistic λ(xᵢ; θᵢ), paired, a function of θ alone.

        Parameters
        ----------
        theta : array_like, shape (n, 1)
            Values of θ ≥ 0, one per observation.
        x : array_like, shape (n, 2)
            The counts (N_on, N_off).
        statistic : str, optional
            One of `statistic_names`; the first by default.

        Returns
        -------
        ndarray, shape (n,)

        Examples
        --------
        >>> from fabulous.examples import OnOff
        >>> model = OnOff(signal=10.0, background=50.0)
        >>> model.evaluate([[1.0]], [[60.0, 50.0]]).round(12)  # the maximum: ν̂ = 1, θ̂ = 1
        array([0.])
        """
        x_array = self._observations(x)
        theta_array = as_parameters("theta", theta, dim=1)
        check_paired(theta_array, x_array)
        if (theta_array < 0).any():
            raise ValueError("theta must be nonnegative for OnOff")
        return self._statistic(statistic)(x_array, theta_array)

    def law(self, parameters: Any, *, statistic: str | None = None) -> Any:
        """The exact law of Λ_θ = λ(X; θ), X ~ F_(θ, ν), at each (θ, ν).

        Parameters
        ----------
        parameters : array_like, shape (n, 2)
        statistic : str, optional

        Returns
        -------
        law
            As `Counting.law`: ``cdf``, ``sf``, ``ppf``, ``support`` and ``pmf``, with
            one support point per pair of counts, shape (n, k).

        Notes
        -----
        Costs n · k evaluations and memory, with k the product of the two counts'
        ranges, about 3 · 10⁴ at the default settings.

        Examples
        --------
        >>> from fabulous.examples import OnOff
        >>> law = OnOff().law([[1.0, 0.6], [1.0, 1.4]], statistic="fixed_background")
        >>> law.ppf(0.9).round(1)  # the background's scale moves the cutoff
        array([11.7, 18. ])
        """
        function = self._statistic(statistic)
        parameters_array = self._parameters(parameters)
        means = self._means(parameters_array)  # (n, 2)
        ranges = [
            np.arange(
                np.min(stats.poisson(means[:, j]).ppf(1e-15)),
                np.max(stats.poisson(means[:, j]).isf(1e-15)) + 1,
            )
            for j in range(2)
        ]
        counts = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 2)
        values = function(counts[None], parameters_array[:, None, :1])  # (n, k)
        # the joint pmf as the outer product of the two counts' pmfs, (n, k)
        on, off = (stats.poisson(means[:, j, None]).pmf(ranges[j][None]) for j in range(2))
        return _DiscreteLaw(values, (on[:, :, None] * off[:, None, :]).reshape(len(on), -1))

    def critical_value(
        self, theta: Any, level: Any, *, nuisance_grid: Any, statistic: str | None = None
    ) -> FloatArray:
        """The exact critical value of the nuisance maximum, max_ν c_α(θ, ν) over a grid.

        Its maximum over the grid's ν is what a `Calibrator` with ``nuisance="max"`` and
        the same ``nuisance_grid`` learns.

        Parameters
        ----------
        theta : array_like, shape (n, 1)
            Values of θ ≥ 0.
        level : float or sequence of float
            Confidence levels 1 − α, in (0, 1).
        nuisance_grid : Grid or array_like, shape (g, 1)
            Values of ν > 0.
        statistic : str, optional
            One of `statistic_names`; the first by default.

        Returns
        -------
        ndarray, shape (n,) for one level or (n, k) for k levels

        Notes
        -----
        Costs g calls of `law` at n parameters each, one per ν: an exact reference for
        tests and docs, on nuisance grids of a few points.

        Examples
        --------
        >>> from fabulous.examples import OnOff
        >>> model = OnOff()
        >>> model.critical_value(
        ...     [[1.0]], 0.9, nuisance_grid=[[0.6], [1.4]], statistic="fixed_background"
        ... ).round(1)  # the larger of the cutoffs at ν = 0.6 and 1.4
        array([18.])
        """
        theta_array = as_parameters("theta", theta, dim=1)
        nu = _as_grid("nuisance_grid", nuisance_grid).points
        if nu.shape[1] != 1:
            raise ValueError(f"nuisance_grid must have shape (g, 1), got shape {nu.shape}")
        if (theta_array < 0).any() or (nu <= 0).any():
            raise ValueError("theta must be nonnegative and nuisance_grid positive for OnOff")
        # one law per ν: a law over all n · g pairs would hold, for every pair, the counts
        # that any ν reaches
        cutoffs = [
            self.law(with_nuisance(theta_array, value[None]), statistic=statistic).ppf(level)
            for value in nu
        ]
        return np.max(np.asarray(cutoffs, dtype=np.float64), axis=0)

    def _parameters(self, parameters: Any) -> FloatArray:
        array = as_parameters("parameters", parameters, dim=2)
        if (array[:, 0] < 0).any() or (array[:, 1] <= 0).any():
            raise ValueError("parameters must have θ ≥ 0 and ν > 0 for OnOff")
        return array

    def _observations(self, x: Any) -> FloatArray:
        return _counts(as_parameters("x", x, dim=2))

    def _means(self, parameters: FloatArray) -> FloatArray:
        theta, nu = parameters[:, 0], parameters[:, 1]
        b = self.background
        return np.column_stack([nu * b + theta * self.signal, nu * self.tau * b])

    def _profile(self, x: FloatArray, theta: FloatArray) -> FloatArray:
        # x (..., 2) and θ (..., 1) broadcastable
        n, m, signal = x[..., 0], x[..., 1], theta[..., 0] * self.signal
        b, tau = self.background, self.tau
        # the maximum over θ ≥ 0, ν > 0: the saturated means, or with θ̂ = 0
        nu_zero = (n + m) / ((1 + tau) * b)
        saturated = n >= m / tau
        best = np.where(
            saturated,
            _on_off_log_likelihood(n, m, n, m),
            _on_off_log_likelihood(n, m, nu_zero * b, nu_zero * tau * b),
        )
        # ν̂(θ) is the positive root of (1 + τ)b²ν² + [(1 + τ)bθs − (n + m)b]ν − mθs = 0;
        # for B > 0 the form 2C/(B + √D) avoids the cancellation of −B + √D
        a2 = (1 + tau) * b**2
        b1 = (1 + tau) * b * signal - (n + m) * b
        c0 = m * signal
        root = np.sqrt(b1**2 + 4 * a2 * c0)
        nu = np.where(
            b1 <= 0,
            (root - b1) / (2 * a2),
            np.divide(2 * c0, b1 + root, out=np.zeros_like(root), where=b1 > 0),
        )
        profiled = _on_off_log_likelihood(n, m, nu * b + signal, nu * tau * b)
        return np.asarray(2 * (best - profiled), np.float64)

    def _fixed_background(self, x: FloatArray, theta: FloatArray) -> FloatArray:
        mean = self.background + self.signal * theta[..., 0]
        return _poisson_ratio(x[..., 0], mean, self.background)


class _ContinuousLaw:
    # a SciPy distribution frozen with parameters of shape (n,)
    def __init__(self, distribution: Any):
        self.distribution = distribution

    def cdf(self, t: Any) -> FloatArray:
        return np.asarray(self.distribution.cdf(t), dtype=np.float64)

    def sf(self, t: Any) -> FloatArray:
        return np.asarray(self.distribution.sf(t), dtype=np.float64)

    def ppf(self, level: Any) -> FloatArray:
        levels = as_levels("level", level)
        quantiles = self.distribution.ppf(levels if levels.ndim == 0 else levels[:, None])
        return np.asarray(quantiles if levels.ndim == 0 else quantiles.T, dtype=np.float64)


class _DiscreteLaw:
    # values (n, k) of the statistic and their probabilities (n, k), at each of n θ
    def __init__(self, values: FloatArray, probabilities: FloatArray):
        order = np.argsort(values, axis=1)
        self.support = np.take_along_axis(values, order, axis=1)
        self.pmf = np.take_along_axis(probabilities, order, axis=1)
        self.cumulative = np.cumsum(self.pmf, axis=1)

    def cdf(self, t: Any) -> FloatArray:
        return np.asarray((self.pmf * (self.support <= np.asarray(t)[:, None])).sum(axis=1))

    def sf(self, t: Any) -> FloatArray:
        return np.asarray((self.pmf * (self.support >= np.asarray(t)[:, None])).sum(axis=1))

    def ppf(self, level: Any) -> FloatArray:
        levels = as_levels("level", level)
        quantiles = np.column_stack([self._ppf(q) for q in np.atleast_1d(levels)])
        return quantiles[:, 0] if levels.ndim == 0 else quantiles

    def _ppf(self, level: float) -> FloatArray:
        reached = self.cumulative >= level
        values = self.support[np.arange(len(reached)), np.argmax(reached, axis=1)]
        return np.where(reached.any(axis=1), values, np.inf)


class _WeightedChiSquare2:
    # w_large Z1² + w_small Z2², by the quadrature in Heteroscedastic's docstring; the
    # integrand is even in u, so the nodes are mapped to [0, π/2] and the integral doubled
    _nodes, _weights = np.polynomial.legendre.leggauss(64)
    _sin, _cos = np.sin(np.pi / 4 * (_nodes + 1)), np.cos(np.pi / 4 * (_nodes + 1))
    _weights = _weights * (np.pi / 2) / np.sqrt(2 * np.pi)

    def __init__(self, w_large: FloatArray, w_small: FloatArray):
        self.w_large, self.w_small = w_large, w_small

    def cdf(self, t: Any) -> FloatArray:
        return self._integral(t, special.erf)

    def sf(self, t: Any) -> FloatArray:
        # P(Λ ≥ t) = P(|Z₁| ≥ a) + ∫ φ(z) P(w₂Z₂² ≥ t − w₁z²) dz over |z| < a, every term
        # positive, so small p-values keep their relative precision
        a = np.sqrt(np.maximum(np.asarray(t, dtype=np.float64), 0.0) / self.w_large)
        return np.asarray(special.erfc(a / np.sqrt(2)) + self._integral(t, special.erfc))

    def _integral(self, t: Any, inner: Any) -> FloatArray:
        # ∫ φ(z) inner(√((t − w₁z²)/(2w₂))) dz over |z| < a, with z = a sin u; at t = +inf
        # the quadrature is undefined and the integral is ∫ φ(z) inner(∞) dz = inner(∞)
        t = np.maximum(np.asarray(t, dtype=np.float64), 0.0)
        infinite = np.isposinf(t)
        t = np.where(infinite, 0.0, t)[:, None]
        a = np.sqrt(t / self.w_large[:, None])
        b = np.sqrt(t / (2 * self.w_small[:, None]))
        integrand = np.exp(-0.5 * (a * self._sin) ** 2) * inner(b * self._cos) * a * self._cos
        return np.asarray(np.where(infinite, inner(np.inf), integrand @ self._weights), np.float64)

    def ppf(self, level: Any) -> FloatArray:
        levels = as_levels("level", level)
        quantiles = np.column_stack([self._ppf(q) for q in np.atleast_1d(levels)])
        return quantiles[:, 0] if levels.ndim == 0 else quantiles

    def _density(self, t: FloatArray) -> FloatArray:
        w1, w2 = self.w_large, self.w_small
        bessel = special.i0e(t * (1 / w2 - 1 / w1) / 4)
        return np.asarray(np.exp(-t / (2 * w1)) * bessel / (2 * np.sqrt(w1 * w2)))

    def _ppf(self, level: float) -> FloatArray:
        # Σ wₖZₖ² lies between w_small·χ²₂ and w_large·χ²₂: a bracket for Newton's method,
        # which falls back to bisection whenever a step would leave it
        quantile = stats.chi2(2).ppf(level)
        low, high = self.w_small * quantile, self.w_large * quantile
        t = (low + high) / 2
        done = np.zeros(len(t), dtype=bool)
        for _ in range(100):  # Newton converges in under 10 steps; bisection halves the bracket
            excess = self.cdf(t) - level
            low, high = np.where(excess < 0, t, low), np.where(excess < 0, high, t)
            step = t - excess / self._density(t)
            done |= np.abs(step - t) <= 1e-12 * t
            inside = (step > low) & (step < high)
            t = np.where(done, t, np.where(inside, step, (low + high) / 2))
            if done.all():
                break
        return np.asarray(t, dtype=np.float64)


class _NormalPrior:
    def __init__(self, dim: int, scale: float):
        self.dim, self.scale = dim, scale

    def log_prob(self, theta: Any) -> FloatArray:
        array = as_parameters("theta", theta, dim=self.dim)
        return np.asarray(stats.norm(0, self.scale).logpdf(array).sum(axis=1), np.float64)

    def sample(self, m: int, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        return self.scale * as_rng("rng", rng).standard_normal((positive_int("m", m), self.dim))


class _UniformPrior:
    def __init__(self, low: FloatArray, high: FloatArray):
        self.low, self.high = low, high

    def log_prob(self, theta: Any) -> FloatArray:
        array = as_parameters("theta", theta, dim=len(self.low))
        logpdf = stats.uniform(self.low, self.high - self.low).logpdf(array)
        return np.asarray(logpdf.sum(axis=1), np.float64)

    def sample(self, m: int, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        size = (positive_int("m", m), len(self.low))
        return as_rng("rng", rng).uniform(self.low, self.high, size=size)


class _GaussianPosterior:
    # N(shrinkage · x + shift, scale² I) on every axis
    def __init__(self, dim: int, shrinkage: float, shift: float, scale: float):
        self.dim, self.shrinkage, self.shift, self.scale = dim, shrinkage, shift, scale

    def mean(self, x: Any) -> FloatArray:
        return self.shrinkage * as_parameters("x", x, dim=self.dim) + self.shift

    def cov(self, x: Any) -> FloatArray:
        return np.full(as_parameters("x", x, dim=self.dim).shape, self.scale**2)

    def log_prob(self, theta: Any, x: Any) -> FloatArray:
        theta_array = as_parameters("theta", theta, dim=self.dim)
        mean = self.mean(x)
        check_paired(theta_array, mean)
        logpdf = stats.norm(mean, self.scale).logpdf(theta_array)
        return np.asarray(logpdf.sum(axis=1), np.float64)

    def sample(self, n: int, x: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        mean = self.mean(x)[:, None, :]
        noise = as_rng("rng", rng).standard_normal(
            (mean.shape[0], positive_int("n", n), mean.shape[2])
        )
        return mean + self.scale * noise


def _noise_scale(theta: FloatArray) -> FloatArray:
    return 0.3 + 0.2 * np.abs(theta)


def _squared_distance(x: FloatArray, theta: FloatArray) -> FloatArray:
    return squared_norm(x - theta)


def _finite(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a number, got {value!r}") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _counts(array: FloatArray) -> FloatArray:
    bad = (array < 0) | (array != np.round(array))
    if bad.any():
        rows = np.flatnonzero(bad.any(axis=1))
        raise ValueError(
            f"x must hold nonnegative integer counts; rows {rows[:10].tolist()} do not"
        )
    return array


def _poisson_ratio(n: FloatArray, mean: FloatArray, background: float) -> FloatArray:
    # 2[ℓ(max(b, n)) − ℓ(mean)], ℓ(μ) = n log μ − μ: the likelihood ratio of a count whose
    # mean is bounded below by the background b
    best = np.maximum(background, n)
    value = special.xlogy(n, best) - best - special.xlogy(n, mean) + mean
    return np.asarray(2 * value, np.float64)


def _on_off_log_likelihood(n: Any, m: Any, on: Any, off: Any) -> Any:
    return special.xlogy(n, on) - on + special.xlogy(m, off) - off


def _positive(name: str, value: Any, *, allow_zero: bool = False) -> float:
    number = _finite(name, value)
    if number < 0 or (number == 0 and not allow_zero):
        expected = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {expected} number, got {value!r}")
    return number
