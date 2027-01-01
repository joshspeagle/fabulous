"""The protocols that trained models satisfy, and the functions that adapt models to them."""

from typing import Any, Protocol, runtime_checkable

from fabulous import adapters
from fabulous._arrays import FloatArray, as_float64, from_package
from fabulous._torch import distribution_device, log_density

__all__ = ["PosteriorModel", "RatioModel", "as_posterior", "as_ratio"]


@runtime_checkable
class PosteriorModel(Protocol):
    """A conditional density π̂(θ ∣ x), evaluated on pairs.

    ``log_prob(theta, x)`` takes parameters of shape (n, p) and observations of shape
    (n, *event_shape) and returns log π̂(θᵢ ∣ xᵢ) for each pair, shape (n,). A model used
    by `Waldo` also has ``sample(n, x, *, rng)``, which takes observations of shape
    (m, *event_shape) and returns n draws from the posterior of each, shape (m, n, p).
    Both are vectorized over pairs: fabulous evaluates a grid by calling them on batches.

    θ arrives as a NumPy array in float64. A PyTorch tensor x arrives as it was passed, with its
    type and device, and any other x as a NumPy array in float64.

    Examples
    --------
    The exact posterior of an example satisfies the protocol:

    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean().posterior
    >>> isinstance(model, fab.PosteriorModel)
    True
    >>> model.log_prob([[0.0], [1.0]], [[0.0], [0.0]]).shape
    (2,)
    """

    def log_prob(self, theta: Any, x: Any) -> Any: ...


@runtime_checkable
class RatioModel(Protocol):
    """A likelihood-to-evidence ratio r̂(x; θ), evaluated on pairs.

    ``log_ratio(theta, x)`` takes parameters of shape (n, p) and observations of shape
    (n, *event_shape) and returns log r̂(xᵢ; θᵢ) = log p(xᵢ ∣ θᵢ) − log p(xᵢ) for each
    pair, shape (n,), up to a term that depends on x alone. It is vectorized over pairs.
    A log likelihood log p(x ∣ θ) is such a model: `ACORE` and `BFF` use only differences
    between values at the same x.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> class Gaussian:
    ...     def log_ratio(self, theta, x):
    ...         return -0.5 * np.sum((np.asarray(x) - theta) ** 2, axis=1)
    >>> isinstance(Gaussian(), fab.RatioModel)
    True
    """

    def log_ratio(self, theta: Any, x: Any) -> Any: ...


def as_posterior(model: Any) -> PosteriorModel:
    """The `PosteriorModel` of a trained posterior.

    Parameters
    ----------
    model : object
        One of, in the order tried:

        - an `sbi` posterior, wrapped in `fab.adapters.SbiPosterior`;
        - an object with ``log_prob(theta, x)``, returned unchanged;
        - a callable ``x -> torch.distributions.Distribution``, such as a conditional
          `zuko` flow, wrapped in `fab.adapters.DistributionPosterior`.

    Returns
    -------
    PosteriorModel

    Raises
    ------
    TypeError
        If the model is none of these, for example an `sbi` density estimator, a PyTorch
        distribution such as a prior, or an `nflows` flow.

    Examples
    --------
    >>> import fabulous as fab
    >>> posterior = fab.examples.GaussianMean().posterior
    >>> fab.as_posterior(posterior) is posterior
    True
    """
    if from_package(model, "sbi"):
        if hasattr(model, "sample_batched"):
            return adapters.SbiPosterior(model)
    elif not _unconditional_distribution(model):
        if isinstance(model, PosteriorModel):
            return model
        if callable(model):
            return adapters.DistributionPosterior(model)
    raise TypeError(
        "model must be an sbi posterior, an object with log_prob(theta, x) or a callable "
        f"x -> torch.distributions.Distribution, got {type(model).__name__}"
        + _hint(model, "posterior")
    )


def _hint(model: Any, wanted: str) -> str:
    if hasattr(model, "build_posterior"):
        return (
            "; an sbi trainer of a posterior, such as NPE, gives one as "
            "trainer.build_posterior(), and an NLE or NRE trainer a network for fab.ACORE or "
            "fab.BFF as trainer.train()"
        )
    if wanted == "posterior" and (
        isinstance(model, RatioModel)
        or any(hasattr(model, name) for name in ("predict_proba", "unnormalized_log_ratio"))
    ):
        return (
            "; a classifier or a ratio estimator gives a statistic as "
            "fab.ACORE(model, reference=...) or fab.BFF(model, reference=...)"
        )
    if from_package(model, "sbi") and adapters._is_density_network(model):
        same = "; θ and x have the same shape here, so the network could be of either density"
        return (same if wanted == "ratio" else "") + (
            "; an sbi network of p(θ ∣ x) gives a posterior as trainer.build_posterior(model), "
            "and one of p(x ∣ θ) a ratio for fab.ACORE or fab.BFF as "
            "fab.adapters.SbiLikelihood(model)"
        )
    if from_package(model, "sbi") and hasattr(model, "state_dict"):
        return "; an sbi density estimator gives a posterior as trainer.build_posterior(model)"
    if wanted == "ratio" and hasattr(model, "log_prob") and not _unconditional_distribution(model):
        return "; a posterior gives a statistic as fab.LogPosterior(model) or fab.Waldo(model)"
    return ""


def as_ratio(model: Any) -> RatioModel:
    """The `RatioModel` of a trained ratio estimator, likelihood network or classifier.

    Parameters
    ----------
    model : object
        One of, in the order tried:

        - an `sbi` ratio estimator, the network that ``NRE.train()`` returns, wrapped in
          `fab.adapters.SbiRatio`;
        - an `sbi` likelihood network, which ``NLE.train()`` returns, wrapped in
          `fab.adapters.SbiLikelihood`. Where θ and x have the same shape it raises, since a
          network of p(θ ∣ x) looks the same: wrap the likelihood network yourself;
        - an object with ``log_ratio(theta, x)``, returned unchanged;
        - a fitted scikit-learn classifier with ``predict_proba``, wrapped in
          `fab.adapters.ClassifierRatio`.

    Returns
    -------
    RatioModel

    Raises
    ------
    TypeError
        If the model is none of these.

    Examples
    --------
    An object with the protocol's method is returned as it is; `fab.adapters` shows the
    adapted kinds.

    >>> import fabulous as fab
    >>> class Ratio:
    ...     def log_ratio(self, theta, x):
    ...         return -0.5 * ((x - theta) ** 2).sum(axis=1)
    >>> ratio = Ratio()
    >>> fab.as_ratio(ratio) is ratio
    True
    """
    if from_package(model, "sbi"):
        if hasattr(model, "unnormalized_log_ratio"):
            return adapters.SbiRatio(model)
        if adapters._is_density_network(model) and model.input_shape != model.condition_shape:
            return adapters.SbiLikelihood(model)
    elif isinstance(model, RatioModel):
        return model
    elif hasattr(model, "predict_proba"):
        return adapters.ClassifierRatio(model)
    raise TypeError(
        "model must be an sbi ratio estimator or likelihood network, an object with "
        "log_ratio(theta, x) or a fitted scikit-learn classifier with predict_proba, got "
        f"{type(model).__name__}" + _hint(model, "ratio")
    )


def _unconditional_distribution(model: Any) -> bool:
    # a torch distribution, such as a prior, or an nflows flow has log_prob but is no
    # posterior of the protocol; it is refused here rather than failing inside torch later
    return from_package(model, "nflows") or any(
        cls.__module__.startswith("torch.distributions") for cls in type(model).__mro__
    )


class _Prior:
    # log π(θ) of a prior with log_prob(theta) (the examples' priors, a PyTorch
    # distribution, evaluated in float64 on the device of its parameters) or logpdf
    # (SciPy), shape (n,); a univariate distribution evaluated elementwise, shape (n, 1),
    # is accepted when p = 1
    def __init__(self, prior: Any):
        if not (hasattr(prior, "log_prob") or hasattr(prior, "logpdf")):
            raise TypeError(
                f"prior must have log_prob(theta) or logpdf(theta), got {type(prior).__name__}"
            )
        self.prior = prior

    def log_prob(self, theta: FloatArray) -> FloatArray:
        if from_package(self.prior, "torch"):
            import torch

            points = torch.tensor(theta, device=distribution_device(self.prior))
            with torch.no_grad():
                values = log_density(self.prior, points)
            values = values.cpu()
        elif hasattr(self.prior, "log_prob"):
            values = self.prior.log_prob(theta)
        else:
            values = self.prior.logpdf(theta)
        array = as_float64("the prior's log density", values)
        if theta.shape[1] == 1 and array.shape == (len(theta), 1):
            array = array[:, 0]
        elif array.ndim == 0 and len(theta) == 1:  # SciPy squeezes a single point
            array = array[None]
        if array.shape != (len(theta),):
            raise ValueError(
                f"the prior's log density must have shape ({len(theta)},), got {array.shape}"
            )
        return array
