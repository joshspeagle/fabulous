"""Adapters from the trained models of other packages to fabulous's model protocols."""

import inspect
import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy import special

from fabulous._arrays import (
    FloatArray,
    as_float64,
    as_observations,
    as_parameters,
    as_rng,
    check_paired,
    positive_int,
    user_stacklevel,
)
from fabulous._torch import (
    TORCH_LOCK,
    evaluation_mode,
    log_density,
    torch_ready,
    torch_seeded,
)
from fabulous.warnings import CalibrationWarning

__all__ = ["ClassifierRatio", "DistributionPosterior", "SbiPosterior", "SbiRatio"]

# Probabilities are clipped to [ε, 1 − ε] so that a classifier's 0 or 1 gives a finite
# log ratio, bounded by logit(1 − ε) ≈ 27.6; past 1% of pairs the classifier, not the
# rare extreme pair, is the problem, and the warning says so (spec §5.2)
_CLIP = 1e-12
_CLIP_WARNING_FRACTION = 0.01


class _TorchPosterior(ABC):
    # the public methods of a PyTorch posterior: validation, conversion and the shapes of
    # the protocol; a subclass sets _network (whose parameters give the dtype and device
    # of NumPy inputs) and implements _log_prob -> (n,) and _draws -> (n, m, p) on tensors

    _network: Any

    def log_prob(self, theta: Any, x: Any) -> FloatArray:
        """log π̂(θᵢ ∣ xᵢ) for each pair.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        x : array_like or tensor, shape (n, *event_shape)

        Returns
        -------
        ndarray, shape (n,)

        Examples
        --------
        >>> posterior.log_prob([[0.0], [1.0]], [[0.0], [0.0]]).shape  # doctest: +SKIP
        (2,)
        """
        import torch

        theta_tensor, x_tensor = _paired_tensors(theta, x, self._network)
        with evaluation_mode(*vars(self).values()), torch.no_grad():
            values = self._log_prob(theta_tensor, x_tensor)
        if tuple(values.shape) != (len(x_tensor),):
            hint = ""
            if values.shape == theta_tensor.shape:
                # a distribution over θ of p independent coordinates, as Normal(x, 1); an
                # (n, n) broadcast, as Normal(x[:, 0], 1), would sum over observations
                hint = (
                    "; make its last axis the event with "
                    "torch.distributions.Independent(distribution, 1)"
                )
            raise ValueError(
                f"the model's log_prob must have shape ({len(x_tensor)},), one value per "
                f"pair, got {tuple(values.shape)}{hint}"
            )
        return as_float64("log_prob", values)

    def sample(self, n: int, x: Any, *, rng: np.random.Generator | int | None = None) -> FloatArray:
        """n draws from the posterior of each observation.

        Parameters
        ----------
        n : int
            The number of draws per observation.
        x : array_like or tensor, shape (m, *event_shape)
        rng : numpy.random.Generator, int or None, optional
            The source of randomness; PyTorch's global state is seeded from it and restored.

        Returns
        -------
        ndarray, shape (m, n, p)

        Examples
        --------
        >>> posterior.sample(1000, [[0.0], [3.0]], rng=0).shape  # doctest: +SKIP
        (2, 1000, 1)
        """
        import torch

        n = positive_int("n", n)
        x_tensor = _observations(x, self._network)
        seeded = torch_seeded(as_rng("rng", rng))
        with evaluation_mode(*vars(self).values()), seeded, torch.no_grad():
            draws = self._draws(n, x_tensor)
        if draws.ndim != 3 or tuple(draws.shape[:2]) != (n, len(x_tensor)):
            raise ValueError(
                f"the model's draws must have shape ({n}, {len(x_tensor)}, p), got "
                f"{tuple(draws.shape)}"
            )
        # one copy that converts to float64 and moves the observations to the front
        return np.ascontiguousarray(draws.transpose(0, 1).cpu().numpy(), dtype=np.float64)

    @abstractmethod
    def _log_prob(self, theta: Any, x: Any) -> Any: ...

    @abstractmethod
    def _draws(self, n: int, x: Any) -> Any: ...


class SbiPosterior(_TorchPosterior):
    """The `PosteriorModel` of an `sbi` posterior.

    It evaluates log π̂(θᵢ ∣ xᵢ) with the posterior's batched method where it has one
    (`DirectPosterior`), and otherwise with its ``potential``, once per distinct
    observation. Both are `sbi`'s unnormalized log posterior, −∞ outside the prior's
    support: `sbi` can renormalize by the posterior mass inside the support, but that
    mass is estimated by sampling, so the density would be random and depend on the batch
    (DECISIONS #21). Draws use the batched sampler where the posterior has one.

    Parameters
    ----------
    posterior : sbi posterior
        A trained posterior, such as the one ``NPE.build_posterior()`` returns.

    Examples
    --------
    >>> import fabulous as fab
    >>> model = fab.adapters.SbiPosterior(posterior)  # doctest: +SKIP
    >>> model.log_prob(theta, x).shape  # doctest: +SKIP
    (100,)
    """

    def __init__(self, posterior: Any):
        if not (hasattr(posterior, "potential") and hasattr(posterior, "sample_batched")):
            raise TypeError(f"posterior must be an sbi posterior, got {type(posterior).__name__}")
        self.posterior = posterior
        self._network = getattr(posterior, "posterior_estimator", None)
        # the batched density is used only where it can be asked for unnormalized
        batched = getattr(posterior, "log_prob_batched", None)
        self._batched = batched is not None and "norm_posterior" in _parameters(batched)
        self._batched_options = _progress_off(posterior.sample_batched)
        self._sample_options = _progress_off(posterior.sample)

    def _log_prob(self, theta: Any, x: Any) -> Any:
        if self._batched:
            try:
                return self.posterior.log_prob_batched(theta[None], x, norm_posterior=False)[0]
            except NotImplementedError:
                pass
        # otherwise the potential, sbi's deterministic unnormalized log posterior, once per
        # distinct observation, with the pairs grouped by sorting
        import torch

        unique, inverse = torch.unique(x, dim=0, return_inverse=True)
        order = torch.argsort(inverse)
        groups = torch.split(order, torch.bincount(inverse).tolist())
        with TORCH_LOCK:  # potential stores the observation on the posterior
            values = torch.cat(
                [
                    self.posterior.potential(theta[rows], x=unique[index][None]).reshape(-1)
                    for index, rows in enumerate(groups)
                ]
            )
        return torch.empty_like(values).index_copy_(0, order, values)

    def _draws(self, n: int, x: Any) -> Any:
        try:
            return self.posterior.sample_batched((n,), x, **self._batched_options)
        except NotImplementedError:
            import torch

            draws = [self.posterior.sample((n,), x=row[None], **self._sample_options) for row in x]
            return torch.stack(draws, dim=1)


class DistributionPosterior(_TorchPosterior):
    """The `PosteriorModel` of a callable that returns a PyTorch distribution.

    ``model(x)`` takes observations of shape (n, *event_shape) and returns a
    `torch.distributions.Distribution` of batch shape (n,) and event shape (p,), such as
    a conditional `zuko` flow called on x. Its log density is −∞ outside the support that
    the distribution declares, and the modules that the model holds or that its functions
    refer to are evaluated in evaluation mode.

    Parameters
    ----------
    model : callable
        ``x -> torch.distributions.Distribution``. Observations given as NumPy arrays are
        converted to tensors with the dtype and device of the model's parameters, if it
        has any, and otherwise PyTorch's default dtype on the CPU.

    Examples
    --------
    A Gaussian posterior centered on the observation:

    >>> import torch
    >>> import fabulous as fab
    >>> def model(x):
    ...     return torch.distributions.Independent(torch.distributions.Normal(x, 1.0), 1)
    >>> posterior = fab.adapters.DistributionPosterior(model)
    >>> posterior.log_prob([[0.0], [1.0]], [[0.0], [0.0]]).round(3)
    array([-0.919, -1.419])
    >>> posterior.sample(5, [[0.0], [3.0]], rng=0).shape
    (2, 5, 1)
    """

    def __init__(self, model: Any):
        if not callable(model):
            raise TypeError(
                "model must be a callable x -> torch.distributions.Distribution, "
                f"got {type(model).__name__}"
            )
        self.model = model
        self._network = model

    def _log_prob(self, theta: Any, x: Any) -> Any:
        return log_density(self.model(x), theta)

    def _draws(self, n: int, x: Any) -> Any:
        return self.model(x).sample((n,))


class SbiRatio:
    """The `RatioModel` of an `sbi` ratio estimator.

    Parameters
    ----------
    estimator : sbi RatioEstimator
        The trained network that ``NRE.train()`` returns; its unnormalized log ratio is
        log r̂(x; θ) up to a term in x alone.

    Examples
    --------
    >>> import fabulous as fab
    >>> ratio = fab.adapters.SbiRatio(estimator)  # doctest: +SKIP
    >>> ratio.log_ratio(theta, x).shape  # doctest: +SKIP
    (100,)
    """

    def __init__(self, estimator: Any):
        if not hasattr(estimator, "unnormalized_log_ratio"):
            raise TypeError(
                f"estimator must be an sbi ratio estimator, got {type(estimator).__name__}"
            )
        self.estimator = estimator

    def log_ratio(self, theta: Any, x: Any) -> FloatArray:
        """log r̂(xᵢ; θᵢ) for each pair.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        x : array_like or tensor, shape (n, *event_shape)

        Returns
        -------
        ndarray, shape (n,)

        Examples
        --------
        >>> ratio.log_ratio([[0.0], [1.0]], [[0.0], [0.0]]).shape  # doctest: +SKIP
        (2,)
        """
        import torch

        theta_tensor, x_tensor = _paired_tensors(theta, x, self.estimator)
        with evaluation_mode(self.estimator), torch.no_grad():
            values = self.estimator.unnormalized_log_ratio(theta_tensor, x_tensor)
        return as_float64("log_ratio", values)


class ClassifierRatio:
    """The `RatioModel` of a probabilistic classifier of joint against marginal pairs.

    A classifier trained to tell pairs (θ, x) drawn from the joint p(θ, x) (label 1) from
    pairs drawn from the product of marginals p(θ) p(x) (label 0), in equal numbers, has
    the odds h/(1 − h) = p(x ∣ θ)/p(x), so

        log r̂(x; θ) = log ĥ(θ, x) − log(1 − ĥ(θ, x)).

    Probabilities are clipped to [1e-12, 1 − 1e-12], with a `CalibrationWarning` when
    more than 1% of pairs are clipped.

    Parameters
    ----------
    classifier : fitted scikit-learn classifier
        With ``predict_proba`` and the classes 0 and 1, fitted on the features
        ``hstack(theta, x.reshape(n, -1))``.

    Examples
    --------
    >>> import numpy as np
    >>> import fabulous as fab
    >>> from sklearn.linear_model import LogisticRegression
    >>> rng = np.random.default_rng(0)
    >>> features, labels = rng.normal(size=(100, 2)), rng.integers(0, 2, 100)
    >>> ratio = fab.adapters.ClassifierRatio(LogisticRegression().fit(features, labels))
    >>> ratio.log_ratio(features[:3, :1], features[:3, 1:]).shape
    (3,)
    """

    def __init__(self, classifier: Any):
        if not hasattr(classifier, "predict_proba"):
            raise TypeError(f"classifier must have predict_proba, got {type(classifier).__name__}")
        classes = np.asarray(getattr(classifier, "classes_", [])).tolist()
        if sorted(classes) != [0, 1]:
            raise ValueError(f"classifier must be fitted on the classes 0 and 1, got {classes}")
        self.classifier = classifier
        self._column = classes.index(1)

    def log_ratio(self, theta: Any, x: Any) -> FloatArray:
        """log r̂(xᵢ; θᵢ) for each pair, the log odds of the classifier.

        Parameters
        ----------
        theta : array_like, shape (n, p)
        x : array_like, shape (n, *event_shape)

        Returns
        -------
        ndarray, shape (n,)

        Raises
        ------
        ValueError
            If the classifier was fitted on another number of features than
            p + x[0].size, or returns a NaN probability.

        Examples
        --------
        >>> import numpy as np
        >>> from sklearn.linear_model import LogisticRegression
        >>> from fabulous.adapters import ClassifierRatio
        >>> rng = np.random.default_rng(0)
        >>> features, labels = rng.normal(size=(100, 2)), rng.integers(0, 2, 100)
        >>> ratio = ClassifierRatio(LogisticRegression().fit(features, labels))
        >>> ratio.log_ratio([[0.0], [0.0]], [[-1.0], [1.0]]).round(3)
        array([0.151, 0.159])
        """
        theta_array = as_parameters("theta", theta)
        x_array = as_float64("x", as_observations("x", x), copy=False)
        check_paired(theta_array, x_array)
        features = np.hstack([theta_array, x_array.reshape(len(x_array), -1)])
        # CatBoost predicts on a wrong number of features without raising
        expected = getattr(self.classifier, "n_features_in_", features.shape[1])
        if expected != features.shape[1]:
            raise ValueError(
                f"the classifier was fitted on {expected} features, but theta and x give "
                f"{theta_array.shape[1]} + {features.shape[1] - theta_array.shape[1]}; fit "
                "it on hstack(theta, x.reshape(n, -1))"
            )
        with evaluation_mode(self.classifier):
            probabilities = self.classifier.predict_proba(features)
        probability = np.asarray(probabilities)[:, self._column]
        bad = np.isnan(probability)
        if bad.any():
            raise ValueError(
                f"the classifier's probability is NaN at pairs {np.flatnonzero(bad)[:10].tolist()}"
            )
        clipped = np.clip(probability, _CLIP, 1 - _CLIP)
        fraction = np.mean(clipped != probability)
        if fraction > _CLIP_WARNING_FRACTION:
            warnings.warn(
                f"the classifier's probability was clipped to [{_CLIP}, 1 - {_CLIP}] on "
                f"{fraction:.1%} of pairs; its log ratios there are bounds, not estimates",
                CalibrationWarning,
                stacklevel=user_stacklevel(),
            )
        return np.asarray(special.logit(clipped), np.float64)


def _parameters(method: Any) -> dict[str, inspect.Parameter]:
    return dict(inspect.signature(method).parameters)


def _progress_off(method: Any) -> dict[str, bool]:
    # sbi's methods differ in whether they take show_progress_bars, by name or in **kwargs
    parameters = _parameters(method).values()
    accepted = any(
        parameter.name == "show_progress_bars" or parameter.kind is parameter.VAR_KEYWORD
        for parameter in parameters
    )
    return {"show_progress_bars": False} if accepted else {}


def _float_dtype_and_device(network: Any) -> tuple[Any, Any]:
    import torch

    parameter = next(network.parameters(), None) if hasattr(network, "parameters") else None
    if parameter is None:
        return torch.get_default_dtype(), None
    return parameter.dtype, parameter.device


def _observations(x: Any, network: Any) -> Any:
    # a tensor is kept; a NumPy array takes the dtype and device of the network's parameters
    x = as_observations("x", x)
    if not isinstance(x, np.ndarray):
        return x
    dtype, device = _float_dtype_and_device(network)
    return _tensor(x, dtype, device)


def _paired_tensors(theta: Any, x: Any, network: Any) -> tuple[Any, Any]:
    # θ takes the network's floating dtype, never that of x, which may hold integer counts
    theta_array = as_parameters("theta", theta)
    x_tensor = _observations(x, network)
    check_paired(theta_array, x_tensor)
    dtype, _ = _float_dtype_and_device(network)
    return _tensor(theta_array, dtype, x_tensor.device), x_tensor


def _tensor(array: FloatArray, dtype: Any, device: Any) -> Any:
    import torch

    return torch.as_tensor(torch_ready(array), dtype=dtype, device=device)
