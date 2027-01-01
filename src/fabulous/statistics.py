"""Test statistics λ(x; θ), oriented so that larger values mean less agreement."""

import functools
import inspect
import types
from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import special
from sklearn.utils import gen_batches

from fabulous._arrays import (
    FloatArray,
    as_float64,
    as_observations,
    as_parameters,
    as_rng,
    check_paired,
    positive_int,
    squared_norm,
    take,
    with_nuisance,
)
from fabulous._torch import evaluation_mode
from fabulous._warnings import warn
from fabulous.adapters import SbiPosterior
from fabulous.grid import Grid, _as_grid
from fabulous.models import _Prior, as_posterior, as_ratio
from fabulous.warnings import CalibrationWarning

__all__ = ["ACORE", "BFF", "LogPosterior", "PosteriorRatio", "Statistic", "Waldo"]

# The default batch gathers about 2²³ entries of observations and parameters, 64 MB in
# float64, whatever their size, so that memory stays bounded (spec §4)
_BATCH_ENTRIES = 2**23

# The largest |Σᵢⱼ − Σⱼᵢ| / √(Σᵢᵢ Σⱼⱼ) taken as rounding. The inverse of a float32 precision
# matrix of 10 parameters and condition number 10⁶ reaches 0.004 (DECISIONS #226)
_ASYMMETRY = 0.01


class _Immutable(ABCMeta):
    # a statistic is frozen once constructed: calibrators and their clones share it, so a
    # change would alter every calibration fitted with it (#73)
    @property
    def __signature__(cls: Any) -> inspect.Signature:
        # inspect.signature of the class would otherwise be that of __call__ below
        own: inspect.Signature | None = vars(cls).get("__signature__")
        return own or inspect.signature(types.MethodType(cls.__init__, cls))

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        statistic = super().__call__(*args, **kwargs)
        statistic._freeze()
        return statistic


class Statistic(metaclass=_Immutable):
    """A test statistic λ(x; θ), larger when x agrees less with θ.

    Wraps a function ``fn(theta, x) -> (n,)`` evaluated on pairs. Every built-in
    statistic is a subclass; `paired` and `grid` are the two ways to evaluate one. A
    statistic's attributes cannot be rebound once it is constructed, since the
    calibrators fitted with it share it: build a new one instead. The model it wraps is
    shared too, so changing that model in place changes the statistic.

    Parameters
    ----------
    fn : callable
        ``fn(theta, x)`` with θ of shape (n, p) and x of shape (n, *event_shape),
        returning one value per pair, shape (n,); θ first, as in ``log_prob(theta, x)``. θ
        arrives as a NumPy array in float64. A PyTorch tensor x arrives as it was passed, with
        its type and device, and any other x, a data frame or integers included, as a NumPy
        array in float64.
    larger_means : {"disagreement", "agreement"}, optional
        What a larger value of ``fn`` means. With ``"agreement"``, such as a likelihood,
        the statistic is −fn, so that larger values mean less agreement.
    discrete : bool, optional
        Whether ``fn`` takes values in a discrete set at each θ, as a function of counts
        does; a calibrator then places its cutoffs relative to those values: a
        ``"quantile"`` calibrator projects them onto the values, and a ``"pvalue"``
        calibrator reads its survival function just below each value. For these two and
        ``"quantile_conformal"``, inference then evaluates ``fn`` at every distinct
        calibration observation for each distinct θ. ``"marginal_conformal"`` and
        ``"partition"`` need no such evaluations.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> distance = fab.Statistic(lambda theta, x: np.abs(x - theta)[:, 0])
    >>> distance.paired([[0.0], [0.0]], [[1.0], [2.0]])
    array([1., 2.])
    >>> distance.grid(fab.Grid([0.0, 1.0, 3.0]), [[1.0]])
    array([[1., 0., 2.]])

    Attributes
    ----------
    discrete : bool
        Whether the statistic takes values in a discrete set at each θ; False for every
        built-in subclass, True for the statistics of the examples of counts.
    randomized : bool
        Whether the statistic draws random numbers, as `Waldo` from a posterior does.
    """

    fn: Any = None
    larger_means = "disagreement"
    discrete = False
    randomized = False
    _frozen = False

    def __init__(
        self,
        fn: Callable[[Any, Any], Any],
        *,
        larger_means: str = "disagreement",
        discrete: bool = False,
    ):
        if not callable(fn):
            raise TypeError(f"fn must be callable fn(theta, x), got {type(fn).__name__}")
        if larger_means not in ("disagreement", "agreement"):
            raise ValueError(
                f'larger_means must be "disagreement" or "agreement", got {larger_means!r}'
            )
        self.fn = fn
        self.larger_means = larger_means
        self.discrete = bool(discrete)

    def __repr__(self) -> str:
        # the constructor's named arguments that differ from their defaults, as
        # scikit-learn shows an estimator; a model by its type, a function by its name.
        # A subclass that stores an argument under another name omits it
        named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        shown = [
            f"{name}={_brief(value)}"
            for name, parameter in inspect.signature(type(self)).parameters.items()
            if parameter.kind in named
            and _differs(value := getattr(self, name, parameter.default), parameter.default)
        ]
        return f"{type(self).__name__}({', '.join(shown)})"

    def __setattr__(self, name: str, value: Any) -> None:
        self._refuse_change(name)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        self._refuse_change(name)
        super().__delattr__(name)

    def _refuse_change(self, name: str) -> None:
        if self._frozen:
            raise AttributeError(
                f"{type(self).__name__} cannot be changed once constructed, since the "
                f"calibrators fitted with it share it; build a new one to change {name}"
            )

    def _freeze(self) -> None:
        object.__setattr__(self, "_frozen", True)

    def __sklearn_clone__(self) -> "Statistic":
        # a clone of a calibrator keeps its statistic: a randomized statistic must be the
        # same object at calibration and at inference, and a model may be large
        return self

    def paired(
        self,
        theta: Any,
        x: Any,
        *,
        batch_size: int | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> FloatArray:
        """λ(xᵢ; θᵢ) for each pair.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        x : array_like or tensor, shape (n, *event_shape)
        batch_size : int, optional
            The number of pairs per model call; the result does not depend on it.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic, such as `Waldo` from a
            posterior; unused by the others.

        Returns
        -------
        ndarray, shape (n,)

        Raises
        ------
        ValueError
            If a value is NaN or −inf, naming the pair; +inf is allowed.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> fab.LogPosterior(model.posterior).paired([[0.0]], [[0.0]]).round(4)
        array([0.8074])
        """
        theta_array = as_parameters("theta", theta)
        x_array = as_observations("x", x)
        check_paired(theta_array, x_array)
        batch = _batch(batch_size, x_array, theta_array.shape[1])
        with evaluation_mode(*vars(self).values()):
            values = self._paired(x_array, theta_array, batch, as_rng("rng", rng))
        return _no_nan(values, "pair {}")

    def grid(
        self,
        grid: Any,
        x: Any,
        *,
        batch_size: int | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> FloatArray:
        """λ(xᵢ; θⱼ) for every observation and every grid point.

        Parameters
        ----------
        grid : Grid or array_like, shape (m, p)
        x : array_like or tensor, shape (n, *event_shape)
        batch_size : int, optional
            The number of pairs per model call; the result does not depend on it.
        rng : numpy.random.Generator, int or None, optional
            The source of randomness of a randomized statistic; unused by the others.

        Returns
        -------
        ndarray, shape (n, m)

        Raises
        ------
        ValueError
            If a value is NaN or −inf, naming the observation and the grid point.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> fab.LogPosterior(model.posterior).grid([0.0, 1.0], [[0.0], [1.0]]).shape
        (2, 2)
        """
        points = _as_grid("grid", grid).points
        x_array = as_observations("x", x)
        batch = _batch(batch_size, x_array, points.shape[1])
        with evaluation_mode(*vars(self).values()):
            values = self._grid(x_array, points, batch, as_rng("rng", rng))
        return _no_nan(values, "observation {} and grid point {}")

    # A statistic is λ(x; θ) = g(x; θ) + h(x) + t(θ): a subclass defines g in _evaluate
    # and, where it has them, h in _offset and t in _theta_term, each computed once per
    # observation or per point; a randomized statistic overrides _paired and _grid

    def _evaluate(self, x: Any, theta: FloatArray) -> FloatArray:
        values = _values("fn", self.fn(theta, x), len(theta))
        return -values if self.larger_means == "agreement" else values

    def _offset(self, x: Any, batch: int) -> FloatArray | None:
        return None

    def _theta_term(self, theta: FloatArray) -> FloatArray | None:
        return None

    def _paired(
        self, x: Any, theta: FloatArray, batch: int, rng: np.random.Generator
    ) -> FloatArray:
        values = _in_batches(self._evaluate, x, theta, batch)
        offset, term = self._offset(x, batch), self._theta_term(theta)
        if offset is not None:
            values += offset
        if term is not None:
            values += term
        return values

    def _grid(self, x: Any, points: FloatArray, batch: int, rng: np.random.Generator) -> FloatArray:
        values = _cross(self._evaluate, x, points, batch)
        offset, term = self._offset(x, batch), self._theta_term(points)
        if offset is not None:
            values += offset[:, None]
        if term is not None:
            values += term[None]
        return values


class LogPosterior(Statistic):
    """The negative log posterior, λ(x; θ) = −log π̂(θ ∣ x).

    A density that leaves out a factor of x gives sets that are longer than they need to be.
    The posterior of an `sbi` likelihood network raises a `CalibrationWarning` for it, which
    names the alternative; the guide "Wrap your model" explains both.

    Parameters
    ----------
    posterior : PosteriorModel or adaptable model
        Anything `fab.as_posterior` accepts.

    Examples
    --------
    >>> import fabulous as fab
    >>> statistic = fab.LogPosterior(fab.examples.GaussianMean().posterior)
    >>> statistic.grid([-1.0, 0.0, 1.0], [[0.0]]).round(3)
    array([[1.432, 0.807, 1.432]])
    """

    def __init__(self, posterior: Any):
        self.posterior = as_posterior(posterior)
        if isinstance(self.posterior, SbiPosterior) and self.posterior._from_likelihood():
            warn(
                "the density of an sbi posterior built from a likelihood network leaves out "
                "p(x), so its sets cover but are longer than they need to be; use the network "
                "that trainer.train() returns, as "
                "fab.BFF(fab.adapters.SbiLikelihood(network), reference=...) or fab.ACORE(...)",
                CalibrationWarning,
            )

    def _evaluate(self, x: Any, theta: FloatArray) -> FloatArray:
        return -_values("log_prob", self.posterior.log_prob(theta, x), len(theta))


class PosteriorRatio(LogPosterior):
    """The negative log ratio of posterior to prior, λ(x; θ) = −[log π̂(θ ∣ x) − log π(θ)].

    The ratio is computed as a difference of log densities, so it stays finite where
    both densities underflow. A θ outside the prior's support, log π(θ) = −inf, has
    λ = +inf whatever the posterior says, so that no confidence set contains it, unless the
    calibration parameters include such θ.

    Parameters
    ----------
    posterior : PosteriorModel or adaptable model
        Anything `fab.as_posterior` accepts.
    prior : distribution
        With ``log_prob(theta)`` returning shape (n,), such as the priors of
        `fab.examples` or a PyTorch distribution of event shape (p,), or a SciPy frozen
        distribution with ``logpdf``.

    Examples
    --------
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> statistic = fab.PosteriorRatio(model.posterior, model.prior)
    >>> statistic.paired([[0.0]], [[0.0]]).round(4)
    array([-0.8047])
    """

    def __init__(self, posterior: Any, prior: Any):
        super().__init__(posterior)
        self.prior = prior
        self._prior = _Prior(prior)

    def _theta_term(self, theta: FloatArray) -> FloatArray:
        # off the prior's support λ is +inf: adding −inf would accept such a θ always, or
        # give NaN where the posterior is also zero
        log_prior = self._prior.log_prob(theta)
        return np.where(np.isneginf(log_prior), np.inf, log_prior)


class Waldo(Statistic):
    """The Waldo statistic, λ(x; θ) = (μ̂(x) − θ)ᵀ Σ̂(x)⁻¹ (μ̂(x) − θ).

    μ̂ and Σ̂ are the mean and covariance of ``n_samples`` draws from the posterior of
    each observation, or the given moment functions with `from_moments`. Covariances are
    inverted by Cholesky factorization, batched over observations.

    From a posterior the statistic is randomized: each call draws afresh from ``rng``,
    once per observation and never per grid point, in chunks that do not depend on
    ``batch_size``. Calibration and inference must then use the same `Waldo` object
    with the same ``n_samples``.

    Parameters
    ----------
    posterior : PosteriorModel or adaptable model
        Anything `fab.as_posterior` accepts, with ``sample(n, x, *, rng)``.
    n_samples : int, optional
        The number of posterior draws per observation, more than p so that the sample
        covariance can be positive definite.

    Examples
    --------
    >>> import fabulous as fab
    >>> statistic = fab.Waldo(fab.examples.GaussianMean().posterior)
    >>> statistic.paired([[0.0], [3.0]], [[0.0], [0.0]], rng=0).round(1)
    array([ 0., 11.])
    """

    posterior: Any = None  # these two for a Waldo from a posterior
    n_samples: int | None = None
    mean: Any = None  # these two for a Waldo from given moments
    cov: Any = None

    def __init__(self, posterior: Any, *, n_samples: int = 1000):
        model = as_posterior(posterior)
        if not hasattr(model, "sample"):
            raise TypeError(
                "posterior must have sample(n, x, *, rng) for Waldo; with a point predictor, "
                "and optionally a variance model, use Waldo.from_moments(mean, cov=None)"
            )
        n_samples = positive_int("n_samples", n_samples)
        if n_samples < 2:
            raise ValueError("n_samples must be at least 2 to estimate a covariance, got 1")
        self.posterior, self.n_samples = model, n_samples
        self.randomized = True

    def __repr__(self) -> str:
        if self.randomized:
            return super().__repr__()
        return f"Waldo.from_moments(mean={_brief(self.mean)}, cov={_brief(self.cov)})"

    @classmethod
    def from_moments(
        cls, mean: Callable[[Any], Any], cov: Callable[[Any], Any] | None = None
    ) -> "Waldo":
        """The Waldo statistic from functions that give the posterior mean and covariance.

        Parameters
        ----------
        mean : callable
            ``mean(x)``: μ̂(x), shape (n, p), or (n,) when p = 1.
        cov : callable or None, optional
            ``cov(x)``: Σ̂(x), symmetric, shape (n, p, p), or its diagonal, shape (n, p), or the
            variances, shape (n,), when p = 1. None takes Σ̂ = I, for a point predictor
            without a variance.

        Returns
        -------
        Waldo
            A deterministic statistic.

        Examples
        --------
        >>> import fabulous as fab
        >>> posterior = fab.examples.GaussianMean().posterior
        >>> statistic = fab.Waldo.from_moments(posterior.mean, posterior.cov)
        >>> statistic.paired([[1.0]], [[0.0]])
        array([1.25])
        >>> fab.Waldo.from_moments(posterior.mean).paired([[1.0]], [[0.0]])  # Σ̂ = 1
        array([1.])
        """
        if not callable(mean):
            raise TypeError(f"mean must be a callable of x, got {type(mean).__name__}")
        if not (cov is None or callable(cov)):
            raise TypeError(f"cov must be a callable of x or None, got {type(cov).__name__}")
        statistic = cls.__new__(cls)
        statistic.mean, statistic.cov = mean, cov
        statistic._freeze()
        return statistic

    def _paired(
        self, x: Any, theta: FloatArray, batch: int, rng: np.random.Generator
    ) -> FloatArray:
        mean, factor = self._moments(x, theta.shape[1], batch, rng)
        return squared_norm(np.einsum("nij,nj->ni", factor, mean - theta))

    def _grid(self, x: Any, points: FloatArray, batch: int, rng: np.random.Generator) -> FloatArray:
        # λ = ‖L⁻¹μ̂ − L⁻¹θ‖², with L⁻¹θ for all points of a block as one batched matmul
        mean, factor = self._moments(x, points.shape[1], batch, rng)
        shift = np.einsum("nij,nj->ni", factor, mean)
        result = np.empty((len(mean), len(points)))
        for rows in gen_batches(len(mean), max(1, batch // points.size)):
            transformed = points[None] @ factor[rows].transpose(0, 2, 1)
            result[rows] = squared_norm(shift[rows, None] - transformed)
        return result

    def _moments(
        self, x: Any, p: int, batch: int, rng: np.random.Generator
    ) -> tuple[FloatArray, FloatArray]:
        # the mean (n, p) and the inverse Cholesky factor L⁻¹ (n, p, p) of each
        # observation's covariance, so that λ = ‖L⁻¹(μ̂ − θ)‖²
        if self.randomized:
            mean, cov = self._sample_moments(x, p, rng)
        elif self.cov is None:  # Σ̂ = I, so L⁻¹ = I
            mean = np.concatenate(
                [_mean(self.mean(x[rows]), p, rows) for rows in gen_batches(len(x), batch)]
            )
            return mean, np.broadcast_to(np.eye(p), (len(mean), p, p))
        else:
            moments = [
                (_mean(self.mean(x[rows]), p, rows), _cov(self.cov(x[rows]), p, rows))
                for rows in gen_batches(len(x), batch)
            ]
            mean = np.concatenate([m for m, _ in moments])
            cov = np.concatenate([c for _, c in moments])
        return mean, _inverse_cholesky(cov)

    def _sample_moments(
        self, x: Any, p: int, rng: np.random.Generator
    ) -> tuple[FloatArray, FloatArray]:
        # chunks of observations of a fixed size, each with its own generator spawned in
        # order, so that the draws do not depend on batch_size
        n_samples = int(self.n_samples or 0)
        if n_samples <= p:
            # n draws span at most n − 1 dimensions: the covariance would be singular
            raise ValueError(f"n_samples must exceed the parameter dimension {p}, got {n_samples}")
        chunk = max(1, _BATCH_ENTRIES // (n_samples * p))
        means, covs = [], []
        for rows, generator in zip(
            gen_batches(len(x), chunk), rng.spawn(-(-len(x) // chunk)), strict=True
        ):
            size = rows.stop - rows.start
            draws = self.posterior.sample(n_samples, x[rows], rng=generator)
            draws = as_float64("samples", draws, copy=False)
            if draws.shape != (size, n_samples, p):
                raise ValueError(
                    f"posterior.sample must return shape ({size}, {n_samples}, {p}), "
                    f"got {draws.shape}"
                )
            mean = draws.mean(axis=1)
            centered = draws - mean[:, None]
            means.append(mean)
            covs.append(centered.transpose(0, 2, 1) @ centered / (n_samples - 1))
        return np.concatenate(means), np.concatenate(covs)


class _ReferenceStatistic(Statistic):
    # λ = h(x) − log r̂(x; θ), with h a reduction of log r̂ over the reference points;
    # with nuisances, log r̂(x; θ) is itself the same reduction of log r̂(x; θ, ν) over
    # the nuisance reference
    def __init__(self, ratio: Any, *, reference: Any, nuisance_reference: Any = None):
        self.ratio = as_ratio(ratio)
        self.reference = _as_grid("reference", reference)
        self.nuisance_reference = None
        if nuisance_reference is not None:
            self.nuisance_reference = _as_grid("nuisance_reference", nuisance_reference)
            if self.nuisance_reference.dim >= self.reference.dim:
                raise ValueError(
                    f"reference has dimension {self.reference.dim}, which must exceed the "
                    f"nuisance_reference's {self.nuisance_reference.dim}: its points are "
                    "(θ′, ν′)"
                )

    @abstractmethod
    def _reduce(self, log_ratio: FloatArray, grid: Grid) -> FloatArray: ...

    def _evaluate(self, x: Any, theta: FloatArray) -> FloatArray:
        nuisance = self.nuisance_reference
        if nuisance is None:
            return -self._log_ratio(x, theta)
        n, g = len(theta), len(nuisance)
        repeated = take(x, np.repeat(np.arange(n), g))
        log_ratio = self._log_ratio(repeated, with_nuisance(theta, nuisance.points))
        return -self._reduce(log_ratio.reshape(n, g), nuisance)

    def _paired(
        self, x: Any, theta: FloatArray, batch: int, rng: np.random.Generator
    ) -> FloatArray:
        self._check_dim(theta)
        return super()._paired(x, theta, self._pairs_per_call(batch), rng)

    def _offset(self, x: Any, batch: int) -> FloatArray:
        # reduced block by block, so that the (n, k) values never exist at once
        points = self.reference.points
        offset = np.empty(len(x))
        for rows in gen_batches(len(x), max(1, batch // len(points))):
            offset[rows] = self._reduce(
                _cross(self._log_ratio, x[rows], points, batch), self.reference
            )
        return offset

    def _grid(self, x: Any, points: FloatArray, batch: int, rng: np.random.Generator) -> FloatArray:
        self._check_dim(points)
        # never with nuisances, whose reference has more columns than the grid
        if not np.array_equal(points, self.reference.points):
            return super()._grid(x, points, self._pairs_per_call(batch), rng)
        # the grid is the reference: its log ratios serve both terms
        log_ratio = _cross(self._log_ratio, x, points, batch)
        return self._reduce(log_ratio, self.reference)[:, None] - log_ratio

    def _pairs_per_call(self, batch: int) -> int:
        # each pair costs g ratio evaluations, so a model call stays near batch pairs
        g = 1 if self.nuisance_reference is None else len(self.nuisance_reference)
        return max(1, batch // g)

    def _log_ratio(self, x: Any, theta: FloatArray) -> FloatArray:
        return _values("log_ratio", self.ratio.log_ratio(theta, x), len(theta))

    def _check_dim(self, theta: FloatArray) -> None:
        q = 0 if self.nuisance_reference is None else self.nuisance_reference.dim
        if theta.shape[1] != self.reference.dim - q:
            less = f", less {q} for the nuisance_reference," if q else ""
            raise ValueError(
                f"reference has dimension {self.reference.dim}{less} so the parameters "
                f"must have dimension {self.reference.dim - q}, got {theta.shape[1]}"
            )


class ACORE(_ReferenceStatistic):
    """The ACORE statistic, λ(x; θ) = max over θ′ in the reference of log r̂(x; θ′) − log r̂(x; θ).

    The likelihood-ratio statistic of a ratio estimator, with the maximum taken over a
    fixed set of reference points (exact at the reference's resolution). The maximum
    costs one ratio evaluation per observation and reference point.

    With nuisance parameters ν, the ratio estimator takes (θ, ν), the reference holds
    points (θ′, ν′), and the second term is profiled over the nuisance reference:

        λ(x; θ) = max over (θ′, ν′) in the reference of log r̂(x; θ′, ν′)
                  − max over ν in the nuisance reference of log r̂(x; θ, ν),

    which costs g ratio evaluations per pair for a nuisance reference of g points.

    Parameters
    ----------
    ratio : RatioModel or adaptable model
        Anything `fab.as_ratio` accepts.
    reference : Grid or array_like, shape (k, p) or (k, p + q)
        The points over which the maximum is taken, with their nuisances if any.
    nuisance_reference : Grid or array_like, shape (g, q), optional
        The values of ν over which the second term is maximized.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> class Gaussian:
    ...     def log_ratio(self, theta, x):
    ...         return -0.5 * np.sum((np.asarray(x) - theta) ** 2, axis=1)
    >>> statistic = fab.ACORE(Gaussian(), reference=np.linspace(-3, 3, 61))
    >>> statistic.paired([[1.0]], [[0.0]])
    array([0.5])
    """

    def __init__(self, ratio: Any, *, reference: Any, nuisance_reference: Any = None):
        # declared here so that a missing reference names this class, not its base
        super().__init__(ratio, reference=reference, nuisance_reference=nuisance_reference)

    def _reduce(self, log_ratio: FloatArray, grid: Grid) -> FloatArray:
        return np.asarray(log_ratio.max(axis=1), np.float64)


class BFF(_ReferenceStatistic):
    """The BFF statistic, λ(x; θ) = log mean over θ′ in the reference of r̂(x; θ′) − log r̂(x; θ).

    The log Bayes factor of θ against the reference, whose points are draws from the
    prior that defines it or a weighted grid (`Grid.weights`); the mean is taken in
    log space with ``logsumexp``.

    With nuisance parameters ν, the ratio estimator takes (θ, ν), the reference holds
    points (θ′, ν′), and the second term is averaged over the nuisance reference in the
    same way: λ(x; θ) = log mean over (θ′, ν′) of r̂(x; θ′, ν′) − log mean over ν of
    r̂(x; θ, ν), at g ratio evaluations per pair for a nuisance reference of g points.

    Parameters
    ----------
    ratio : RatioModel or adaptable model
        Anything `fab.as_ratio` accepts.
    reference : Grid or array_like, shape (k, p) or (k, p + q)
        The points over which the mean is taken, weighted by the grid's weights if it has
        any, and equally otherwise, with their nuisances if any.
    nuisance_reference : Grid or array_like, shape (g, q), optional
        The values of ν over which the second term is averaged, weighted by its own
        grid weights if it has any, and equally otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> class Gaussian:
    ...     def log_ratio(self, theta, x):
    ...         return -0.5 * np.sum((np.asarray(x) - theta) ** 2, axis=1)
    >>> statistic = fab.BFF(Gaussian(), reference=[[0.0], [2.0]])
    >>> statistic.paired([[1.0]], [[0.0]]).round(4)
    array([-0.0662])
    """

    def __init__(self, ratio: Any, *, reference: Any, nuisance_reference: Any = None):
        # declared here so that a missing reference names this class, not its base
        super().__init__(ratio, reference=reference, nuisance_reference=nuisance_reference)

    def _reduce(self, log_ratio: FloatArray, grid: Grid) -> FloatArray:
        weights = grid.weights
        if weights is None:
            weights = np.full(len(grid), 1 / len(grid))
        return np.asarray(special.logsumexp(log_ratio, axis=1, b=weights), np.float64)


def _batch(batch_size: int | None, x: Any, p: int) -> int:
    if batch_size is not None:
        return positive_int("batch_size", batch_size)
    return max(1, _BATCH_ENTRIES // (int(np.prod(x.shape[1:])) + p))


def _values(name: str, values: Any, n: int) -> FloatArray:
    # the one check on every model's output: one float64 value per pair
    array = as_float64(name, values, copy=False)
    if array.shape != (n,):
        raise ValueError(f"{name} must return shape ({n},), one value per pair, got {array.shape}")
    return array


def _no_nan(values: FloatArray, where: str) -> FloatArray:
    # +inf is the largest value; NaN and −inf, which would accept θ at every level, are errors
    bad = np.isnan(values) | np.isneginf(values)
    if bad.any():
        index = tuple(np.argwhere(bad)[0])
        value = "NaN" if np.isnan(values[index]) else "-inf"
        raise ValueError(f"the statistic is {value} at {where.format(*index)}")
    return values


def _in_batches(
    function: Callable[[Any, FloatArray], FloatArray], x: Any, theta: FloatArray, batch: int
) -> FloatArray:
    return np.concatenate(
        [function(x[rows], theta[rows]) for rows in gen_batches(len(theta), batch)]
    )


def _cross(
    function: Callable[[Any, FloatArray], FloatArray], x: Any, points: FloatArray, batch: int
) -> FloatArray:
    # function on every (observation, point) pair: whole observations per batch, each
    # against every point, or, when the points alone exceed a batch, one observation
    # against a batch of points at a time
    n, m = len(x), len(points)
    result = np.empty((n, m))
    if m <= batch:
        for rows in gen_batches(n, batch // m):
            size = rows.stop - rows.start
            repeated = take(x, np.repeat(np.arange(rows.start, rows.stop), m))
            values = function(repeated, np.tile(points, (size, 1)))
            result[rows] = values.reshape(size, m)
    else:
        for row in range(n):
            for columns in gen_batches(m, batch):
                repeated = take(x, np.full(columns.stop - columns.start, row))
                result[row, columns] = function(repeated, points[columns])
    return result


def _mean(value: Any, p: int, rows: slice) -> FloatArray:
    array = as_parameters("mean(x)", value, dim=p)
    _check_rows("mean(x)", array, rows)
    return array


def _cov(value: Any, p: int, rows: slice) -> FloatArray:
    array = as_float64("cov(x)", value)
    if array.ndim <= 2:
        array = as_parameters("cov(x)", array, dim=p)[:, :, None] * np.eye(p)  # a diagonal
    elif array.shape[1:] != (p, p):
        raise ValueError(f"cov(x) must return shape (n, {p}, {p}) or (n, {p}), got {array.shape}")
    _check_rows("cov(x)", array, rows)
    _check_symmetric(array, rows.start)
    return array


def _check_symmetric(cov: FloatArray, start: int) -> None:
    # the Cholesky factorization reads the lower triangle alone
    scale = np.sqrt(np.abs(np.diagonal(cov, axis1=1, axis2=2)))
    allowed = _ASYMMETRY * scale[:, :, None] * scale[:, None, :]
    bad = (np.abs(cov - cov.transpose(0, 2, 1)) > allowed).any(axis=(1, 2))
    if bad.any():
        raise ValueError(
            "cov(x) must return symmetric matrices, and that of observation "
            f"{start + bad.argmax()} is not; a covariance is L @ L.T for a Cholesky factor L"
        )


def _check_rows(name: str, array: FloatArray, rows: slice) -> None:
    if len(array) != rows.stop - rows.start:
        raise ValueError(
            f"{name} must return one row per observation, {rows.stop - rows.start}, "
            f"got {len(array)}"
        )


def _inverse_cholesky(cov: FloatArray) -> FloatArray:
    try:
        factor = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        # the same test as the batched factorization, one matrix at a time, so that the
        # index reported is the one that failed (an eigenvalue test can disagree with it)
        for index, matrix in enumerate(cov):
            try:
                np.linalg.cholesky(matrix)
            except np.linalg.LinAlgError:
                raise ValueError(
                    f"the covariance of observation {index} is not positive definite"
                ) from None
        raise
    identity = np.broadcast_to(np.eye(cov.shape[1]), cov.shape)
    return np.linalg.solve(factor, identity)


def _brief(value: Any) -> str:
    if value is None or isinstance(value, bool | int | float | str):
        return repr(value)
    if isinstance(value, functools.partial):
        arguments = [_brief(argument) for argument in value.args]
        arguments += [f"{key}={_brief(argument)}" for key, argument in value.keywords.items()]
        return f"partial({', '.join([_brief(value.func), *arguments])})"
    if isinstance(value, type):
        return value.__qualname__
    if callable(value):
        name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
        if name is not None:
            return str(name)
    return type(value).__name__


def _differs(value: Any, default: Any) -> bool:
    # the defaults are None, a bool, a number or a string
    return value is not default and not (
        isinstance(value, bool | int | float | str) and value == default
    )
