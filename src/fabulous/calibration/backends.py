"""Calibration learners: the default gradient boosting, neural quantile regression, and
CatBoost quantile regression and a monotone classifier behind an optional extra."""

import itertools
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler

from fabulous._arrays import (
    FloatArray,
    as_float64,
    as_levels,
    as_parameters,
    as_rng,
    import_extra,
    import_torch,
    positive_int,
    torch_seeded,
)

__all__ = [
    "NeuralQuantile",
    "boosting_monotone",
    "boosting_quantile",
    "catboost_monotone",
    "catboost_quantile",
]

# The reference learners' setting (spec §7.6): the regularized setting of the benchmarks of
# issue #4, whose minimum leaf size is the smoothing that controls the local error (§2.2);
# the coverage classifier of the diagnostics shares it (§10.1)
_BOOSTING = {
    "learning_rate": 0.05,
    "max_iter": 500,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 50,
    "early_stopping": True,
    "n_iter_no_change": 20,
    "validation_fraction": 0.1,
}

# CatBoost's names for its logging option, of which it accepts only one
_LOGGING = ("verbose", "silent", "logging_level", "verbose_eval")


def boosting_quantile(level: float, **options: Any) -> HistGradientBoostingRegressor:
    """The default ``"quantile"`` learner, scikit-learn's gradient boosting quantile regression.

    An unfitted ``HistGradientBoostingRegressor`` minimizing the pinball loss
    ρ_q(t − f(θ)) = max(q (t − f), (q − 1)(t − f)) at q = ``level``, with learning rate
    0.05, at most 500 iterations with early stopping (20 rounds, 10% validation), at most
    15 leaves and at least 50 samples per leaf. It is itself the callable
    ``Calibrator(estimator=...)`` takes; `functools.partial` sets options.

    Parameters
    ----------
    level : float
        The level q in (0, 1).
    **options
        Options of ``HistGradientBoostingRegressor``, which replace the setting above,
        the loss and the level included. A calibrator seeds the learner from its ``rng``
        unless ``random_state`` is given.

    Returns
    -------
    sklearn.ensemble.HistGradientBoostingRegressor
        The unfitted regressor.

    Examples
    --------
    >>> from functools import partial
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import boosting_quantile
    >>> smoother = partial(boosting_quantile, min_samples_leaf=500)
    >>> calibrator = fab.Calibrator(levels=0.9, estimator=smoother)
    """
    if np.ndim(level) != 0:
        raise ValueError(f"level must be one number in (0, 1), got {level!r}")
    level = float(as_levels("level", level))
    options = {"loss": "quantile", "quantile": level, **_BOOSTING, **options}
    return HistGradientBoostingRegressor(**options)


def boosting_monotone(dim: int, **options: Any) -> HistGradientBoostingClassifier:
    """The default ``"pvalue"`` learner, a gradient boosting classifier monotone in τ.

    An unfitted ``HistGradientBoostingClassifier`` that estimates
    Ĝ(τ ∣ θ) = P(T ≥ τ ∣ θ) from the features (τ, θ), with the monotone constraint −1
    on τ, so the sets are nested in the level, in the setting of `boosting_quantile`.
    scikit-learn places the constraint by column, so it needs the number of columns of
    the calibration parameters: p, or p + q with q nuisances under ``nuisance="max"``,
    which a calibrator checks before it evaluates the statistic. A calibrator holds out
    its early-stopping share of whole calibration pairs, drawn from its rng, and passes
    them as ``X_val`` and ``y_val``, for this learner and for any unwrapped
    ``HistGradientBoostingClassifier`` given as ``estimator``: each pair gives several
    rows that share its statistic, so a split of rows would leak (spec §7.6).

    Parameters
    ----------
    dim : int
        The number of columns of the calibration parameters, at least 1.
    **options
        Options of ``HistGradientBoostingClassifier``, which replace the setting above,
        the constraint included. A calibrator seeds the learner from its ``rng`` unless
        ``random_state`` is given.

    Returns
    -------
    sklearn.ensemble.HistGradientBoostingClassifier
        The unfitted classifier.

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import boosting_monotone
    >>> estimator = boosting_monotone(1, min_samples_leaf=200)
    >>> calibrator = fab.Calibrator(method="pvalue", estimator=estimator)
    """
    dim = positive_int("dim", dim)
    options = {"monotonic_cst": [-1] + [0] * dim, **_BOOSTING, **options}
    return HistGradientBoostingClassifier(**options)


def _catboost_options(options: dict[str, Any]) -> dict[str, Any]:
    # lf2i's setting without its search (issue #4): CatBoost's defaults, silent and
    # writing no files, unless the options say otherwise
    quiet = {} if any(name in options for name in _LOGGING) else {"verbose": False}
    return {"allow_writing_files": False, **quiet, **options}


def catboost_quantile(level: float, **options: Any) -> Any:
    """CatBoost quantile regression of the statistic on θ, for ``method="quantile"``.

    An unfitted ``catboost.CatBoostRegressor`` minimizing the pinball loss
    ρ_q(t − f(θ)) = max(q (t − f), (q − 1)(t − f)) at q = ``level`` over oblivious
    trees. The function is the callable from a level to an unfitted regressor that
    ``Calibrator(estimator=...)`` takes for ``"quantile"``; `functools.partial` sets
    options.

    Parameters
    ----------
    level : float
        The level q in (0, 1).
    **options
        CatBoost's options, which replace its defaults (1,000 iterations, depth 6) and
        the silent logging and the loss or constraint set here. A calibrator seeds the
        learner from its ``rng`` unless ``random_state`` or ``random_seed`` is given.

    Returns
    -------
    catboost.CatBoostRegressor

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import catboost_quantile
    >>> calibrator = fab.Calibrator(levels=[0.68, 0.95], estimator=catboost_quantile)
    """
    catboost = import_extra("catboost", "CatBoost", "catboost")
    options = {"loss_function": f"Quantile:alpha={level}", **options}
    return catboost.CatBoostRegressor(**_catboost_options(options))


def catboost_monotone(**options: Any) -> Any:
    """CatBoost classifier non-increasing in its first feature, for ``method="pvalue"``.

    An unfitted ``catboost.CatBoostClassifier`` that estimates
    Ĝ(τ ∣ θ) = P(T ≥ τ ∣ θ) from the augmented pairs ((τ, θ), 1{t ≥ τ}), with the
    monotone constraint −1 on τ, so the sets are nested in the level.

    Parameters
    ----------
    **options
        CatBoost's options, which replace its defaults (1,000 iterations, depth 6) and
        the silent logging and the loss or constraint set here. A calibrator seeds the
        learner from its ``rng`` unless ``random_state`` or ``random_seed`` is given.

    Returns
    -------
    catboost.CatBoostClassifier

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import catboost_monotone
    >>> estimator = catboost_monotone()  # doctest: +SKIP
    >>> calibrator = fab.Calibrator(method="pvalue", estimator=estimator)  # doctest: +SKIP
    """
    catboost = import_extra("catboost", "CatBoost", "catboost")
    options = {"monotone_constraints": "0:-1", **options}
    return catboost.CatBoostClassifier(**_catboost_options(options))


class NeuralQuantile(RegressorMixin, BaseEstimator):
    """Neural quantile regression of the statistic on θ, for ``method="quantile"``.

    A fully connected ReLU network f minimizes the mean pinball loss ρ_q(t − f(θ)) with
    Adam over minibatches, on θ scaled to [0, 1] by the training range; at prediction θ
    is clipped to that range, so f extrapolates as a constant. This is the network of
    `lf2i` (hidden widths 64 and 64, 100 epochs, minibatches of 64, Adam's learning rate
    10⁻³), whose local coverage error was the lowest of the general learners of issue
    #4, in float64. The class is a callable from a level to an unfitted regressor, as
    ``Calibrator(estimator=...)`` takes for ``"quantile"``.

    Parameters
    ----------
    quantile : float
        The level q in (0, 1).
    hidden : tuple of int, optional
        Widths of the hidden layers.
    epochs : int, optional
        Passes over the data.
    batch_size : int, optional
        Pairs per minibatch.
    learning_rate : float, optional
        Adam's step size.
    random_state : int, optional
        The seed of the initialization and the minibatch order; a calibrator sets it
        from its ``rng`` when None.

    Notes
    -----
    The cost is epochs · n / batch_size steps per level, each of cost
    O(batch_size · Σ widths²): about a minute per level at n = 50,000 on one CPU
    thread in issue #4, mostly the overhead of each step, so a larger ``batch_size``
    is the main lever on the cost.

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import NeuralQuantile
    >>> calibrator = fab.Calibrator(levels=[0.68, 0.95], estimator=NeuralQuantile)
    """

    def __init__(
        self,
        quantile: float = 0.5,
        *,
        hidden: tuple[int, ...] = (64, 64),
        epochs: int = 100,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        random_state: int | None = None,
    ):
        self.quantile = quantile
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "NeuralQuantile":
        """Fit to θ of shape (n, p) and statistics of shape (n,)."""
        torch = import_torch()
        as_levels("quantile", self.quantile)
        sizes = {"epochs": self.epochs, "batch_size": self.batch_size}
        sizes |= {f"hidden[{i}]": width for i, width in enumerate(self.hidden)}
        for name, size in sizes.items():
            if not isinstance(size, int | np.integer) or size < 1:
                raise ValueError(f"{name} must be a positive integer, got {size!r}")
        theta, t = as_parameters("X", X), as_float64("y", y, copy=False)
        if t.shape != (len(theta),):
            raise ValueError(
                f"y must have shape ({len(theta)},), one value per row of X, got {t.shape}"
            )
        self.scaler_ = MinMaxScaler(clip=True).fit(theta)
        inputs = torch.from_numpy(self.scaler_.transform(theta))
        targets = torch.from_numpy(np.require(t, requirements="W"))  # PyTorch warns on read-only
        widths = [theta.shape[1], *self.hidden]
        with torch_seeded(as_rng(self.random_state)):
            layers: list[Any] = []
            for width_in, width_out in itertools.pairwise(widths):
                layers += [torch.nn.Linear(width_in, width_out), torch.nn.ReLU()]
            self.network_ = torch.nn.Sequential(*layers, torch.nn.Linear(widths[-1], 1)).double()
            optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate)
            for _ in range(self.epochs):
                order = torch.randperm(len(t))
                batches = zip(
                    inputs[order].split(self.batch_size),
                    targets[order].split(self.batch_size),
                    strict=True,
                )
                for batch_inputs, batch_targets in batches:
                    errors = batch_targets - self.network_(batch_inputs)[:, 0]
                    loss = torch.maximum(self.quantile * errors, (self.quantile - 1) * errors)
                    optimizer.zero_grad()
                    loss.mean().backward()
                    optimizer.step()
        return self

    def predict(self, X: Any) -> FloatArray:
        """The fitted quantile at each row of θ, shape (n,)."""
        torch = import_torch()
        scaled = self.scaler_.transform(as_float64("X", X, copy=False))
        with torch.no_grad():
            return np.asarray(self.network_(torch.from_numpy(scaled))[:, 0].numpy(), np.float64)
