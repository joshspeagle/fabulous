"""Calibration learners behind optional extras: CatBoost and neural quantile regression."""

import itertools
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from fabulous._arrays import FloatArray, as_float64, import_torch, torch_seeded

__all__ = ["CatBoostMonotone", "CatBoostQuantile", "NeuralQuantile"]


def _import_catboost() -> Any:
    try:
        import catboost
    except ImportError as error:
        raise ImportError(
            "this needs CatBoost; install it with pip install 'fabulous-sbi[catboost]'"
        ) from error
    return catboost


class CatBoostQuantile(RegressorMixin, BaseEstimator):
    """CatBoost quantile regression of the statistic on θ, for ``method="quantile"``.

    Minimizes the pinball loss ρ_q(t − f(θ)) = max(q (t − f), (q − 1)(t − f)) over
    oblivious trees, with CatBoost's defaults otherwise, as `lf2i` did without a search.
    The class is a callable from a level to an unfitted regressor, as
    ``Calibrator(estimator=...)`` takes for ``"quantile"``; `functools.partial` sets
    other options.

    Parameters
    ----------
    quantile : float
        The level q in (0, 1).
    iterations : int, optional
        Boosting rounds.
    depth : int, optional
        Tree depth.
    learning_rate : float, optional
        CatBoost chooses it from the data when None.
    random_state : int, optional
        The seed; a calibrator sets it from its ``rng`` when None.

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import CatBoostQuantile
    >>> calibrator = fab.Calibrator(levels=[0.68, 0.95], estimator=CatBoostQuantile)
    """

    def __init__(
        self,
        quantile: float = 0.5,
        *,
        iterations: int = 1000,
        depth: int = 6,
        learning_rate: float | None = None,
        random_state: int | None = None,
    ):
        self.quantile = quantile
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "CatBoostQuantile":
        """Fit to θ of shape (n, p) and statistics of shape (n,)."""
        catboost = _import_catboost()
        self.model_ = catboost.CatBoostRegressor(
            loss_function=f"Quantile:alpha={self.quantile}", **_catboost_options(self)
        ).fit(as_float64("X", X), as_float64("y", y))
        return self

    def predict(self, X: Any) -> FloatArray:
        """The fitted quantile at each row of θ, shape (n,)."""
        return np.asarray(self.model_.predict(as_float64("X", X)), np.float64)


class CatBoostMonotone(ClassifierMixin, BaseEstimator):
    """CatBoost classifier non-increasing in its first feature, for ``method="pvalue"``.

    It estimates Ĝ(τ ∣ θ) = P(T ≥ τ ∣ θ) from the augmented pairs ((τ, θ), 1{t ≥ τ}),
    with CatBoost's monotone constraint −1 on τ, so the sets are nested in the level.

    Parameters
    ----------
    iterations : int, optional
        Boosting rounds.
    depth : int, optional
        Tree depth.
    learning_rate : float, optional
        CatBoost chooses it from the data when None.
    random_state : int, optional
        The seed; a calibrator sets it from its ``rng`` when None.

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import CatBoostMonotone
    >>> calibrator = fab.Calibrator(method="pvalue", estimator=CatBoostMonotone())
    """

    def __init__(
        self,
        *,
        iterations: int = 1000,
        depth: int = 6,
        learning_rate: float | None = None,
        random_state: int | None = None,
    ):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "CatBoostMonotone":
        """Fit to features (τ, θ) of shape (n, 1 + p) and labels 1{t ≥ τ} of shape (n,)."""
        catboost = _import_catboost()
        self.model_ = catboost.CatBoostClassifier(
            monotone_constraints="0:-1", **_catboost_options(self)
        ).fit(as_float64("X", X), np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """Class probabilities, shape (n, 2), in the order of ``classes_``."""
        return np.asarray(self.model_.predict_proba(as_float64("X", X)), np.float64)


def _catboost_options(estimator: Any) -> dict[str, Any]:
    return {
        "iterations": estimator.iterations,
        "depth": estimator.depth,
        "learning_rate": estimator.learning_rate,
        "random_seed": estimator.random_state,
        "verbose": False,
        "allow_writing_files": False,
    }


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
    thread in issue #4.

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
        theta, t = as_float64("X", X), as_float64("y", y)
        self.low_, self.high_ = theta.min(axis=0), theta.max(axis=0)
        inputs = torch.from_numpy(self._scaled(theta))
        targets = torch.from_numpy(t)
        widths = [theta.shape[1], *self.hidden]
        with torch_seeded(np.random.default_rng(self.random_state)):
            layers: list[Any] = []
            for width_in, width_out in itertools.pairwise(widths):
                layers += [torch.nn.Linear(width_in, width_out), torch.nn.ReLU()]
            self.network_ = torch.nn.Sequential(*layers, torch.nn.Linear(widths[-1], 1)).double()
            optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate)
            for _ in range(self.epochs):
                for batch in torch.randperm(len(t)).split(self.batch_size):
                    errors = targets[batch] - self.network_(inputs[batch])[:, 0]
                    loss = torch.maximum(self.quantile * errors, (self.quantile - 1) * errors)
                    optimizer.zero_grad()
                    loss.mean().backward()
                    optimizer.step()
        return self

    def predict(self, X: Any) -> FloatArray:
        """The fitted quantile at each row of θ, shape (n,)."""
        torch = import_torch()
        scaled = np.clip(self._scaled(as_float64("X", X)), 0.0, 1.0)
        with torch.no_grad():
            return np.asarray(self.network_(torch.from_numpy(scaled))[:, 0].numpy(), np.float64)

    def _scaled(self, theta: FloatArray) -> FloatArray:
        # a coordinate constant in training scales to 0 rather than dividing by zero
        span = np.where(self.high_ > self.low_, self.high_ - self.low_, 1.0)
        return np.asarray((theta - self.low_) / span, np.float64)
