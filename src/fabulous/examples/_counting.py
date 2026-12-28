"""Poisson counting models: a known background, and one measured in a control region."""

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import special, stats

from fabulous._arrays import FloatArray, as_parameters, as_rng, check_paired, with_nuisance
from fabulous.examples._base import _Example, _Named, _positive, _UniformPrior
from fabulous.examples._laws import _DiscreteLaw
from fabulous.grid import _as_grid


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

    def _law(self, theta: FloatArray) -> _DiscreteLaw:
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
