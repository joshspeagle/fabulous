"""Gaussian models: a conjugate mean, and noise that grows with the parameter."""

from typing import Any

import numpy as np
from scipy import stats

from fabulous._arrays import (
    FloatArray,
    as_parameters,
    as_rng,
    check_paired,
    positive_int,
    squared_norm,
)
from fabulous.examples._base import _Example, _finite, _NormalPrior, _positive, _UniformPrior
from fabulous.examples._laws import _ContinuousLaw, _WeightedChiSquare2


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

    def _noncentral(self, theta: FloatArray, scale: float, loc: float = 0.0) -> _ContinuousLaw:
        nc = (1 - self.shrinkage) ** 2 * squared_norm(theta) / (self.shrinkage * self.sigma) ** 2
        return _ContinuousLaw(stats.ncx2(self.theta_dim, nc, loc=loc, scale=scale))

    def _waldo_law(self, theta: FloatArray) -> _ContinuousLaw:
        return self._noncentral(theta, scale=self.shrinkage)

    def _log_posterior_law(self, theta: FloatArray) -> _ContinuousLaw:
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
