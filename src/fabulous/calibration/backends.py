"""Calibration learners behind optional extras: CatBoost and neural quantile regression and a
monotone CatBoost classifier."""

import itertools
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import MinMaxScaler

from fabulous._arrays import (
    FloatArray,
    as_float64,
    as_rng,
    import_extra,
    import_torch,
    torch_seeded,
)

__all__ = ["NeuralQuantile", "catboost_monotone", "catboost_quantile"]

# lf2i's CatBoost setting without its search (issue #4): CatBoost's defaults, silent
_CATBOOST = {"iterations": 1000, "depth": 6, "verbose": False, "allow_writing_files": False}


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
        CatBoost's options, replacing the defaults of 1,000 iterations and depth 6. A
        calibrator seeds the learner from its ``rng`` unless ``random_state`` is given.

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
    return catboost.CatBoostRegressor(
        loss_function=f"Quantile:alpha={level}", **(_CATBOOST | options)
    )


def catboost_monotone(**options: Any) -> Any:
    """CatBoost classifier non-increasing in its first feature, for ``method="pvalue"``.

    An unfitted ``catboost.CatBoostClassifier`` that estimates
    Ĝ(τ ∣ θ) = P(T ≥ τ ∣ θ) from the augmented pairs ((τ, θ), 1{t ≥ τ}), with the
    monotone constraint −1 on τ, so the sets are nested in the level.

    Parameters
    ----------
    **options
        CatBoost's options, replacing the defaults of 1,000 iterations and depth 6. A
        calibrator seeds the learner from its ``rng`` unless ``random_state`` is given.

    Returns
    -------
    catboost.CatBoostClassifier

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import catboost_monotone
    >>> calibrator = fab.Calibrator(method="pvalue", estimator=catboost_monotone())
    """
    catboost = import_extra("catboost", "CatBoost", "catboost")
    return catboost.CatBoostClassifier(monotone_constraints="0:-1", **(_CATBOOST | options))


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
        theta, t = as_float64("X", X, copy=False), as_float64("y", y, copy=False)
        self.scaler_ = MinMaxScaler(clip=True).fit(theta)
        inputs = torch.from_numpy(self.scaler_.transform(theta))
        targets = torch.from_numpy(t)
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
