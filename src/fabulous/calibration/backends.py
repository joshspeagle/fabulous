"""Calibration learners: gradient boosting, neural quantile regression, a neural
classifier monotone in the cutoff, and CatBoost behind an optional extra."""

import copy
import itertools
from typing import Any

import numpy as np
from scipy import special
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from fabulous._arrays import (
    FloatArray,
    as_float64,
    as_levels,
    as_parameters,
    as_rng,
    import_extra,
    positive_int,
    torch_seeded,
)

__all__ = [
    "NeuralMonotone",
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

# rows per evaluation of NeuralMonotone: one shape for every call, so that a row's
# result does not depend on the rows beside it
_BLOCK_ROWS = 4096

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
        import torch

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
                    torch.split(inputs[order], self.batch_size),
                    torch.split(targets[order], self.batch_size),
                    strict=True,
                )
                for batch_inputs, batch_targets in batches:
                    errors = batch_targets - self.network_(batch_inputs)[:, 0]
                    loss = torch.maximum(self.quantile * errors, (self.quantile - 1) * errors)
                    optimizer.zero_grad()
                    torch.autograd.backward(loss.mean())
                    optimizer.step()
        return self

    def predict(self, X: Any) -> FloatArray:
        """The fitted quantile at each row of θ, shape (n,)."""
        import torch

        scaled = self.scaler_.transform(as_float64("X", X, copy=False))
        with torch.no_grad():
            return np.asarray(self.network_(torch.from_numpy(scaled))[:, 0].numpy(), np.float64)


class NeuralMonotone(ClassifierMixin, BaseEstimator):
    """A neural classifier monotone in the cutoff τ, for ``method="pvalue"``.

    It estimates the survival function Ĝ(τ ∣ θ) = P(Λ_θ ≥ τ) from the features (τ, θ) as

        logit Ĝ(τ ∣ θ) = a(θ) − s(θ) z − Σₖ cₖ(θ) σ((z − κₖ)/h),  s, cₖ ≥ 0,

    where z = Φ⁻¹(F̂(τ)) is the cutoff mapped through the empirical distribution F̂ of the
    training cutoffs and the standard normal quantile, σ is the logistic function, the
    knots κₖ are ``knots`` quantiles of z from 2% to 98%, h is ``width``, and a, s and
    cₖ are the outputs of a network of two tanh layers on standardized θ, s and cₖ
    through a softplus. Every term is non-increasing in τ, so Ĝ is, at every θ, and the
    sets are nested in the level by construction.

    It minimizes the binary cross-entropy with AdamW over minibatches and keeps an
    exponential moving average of the weights (Polyak averaging) with the decay
    min(``average``, (1 + t)/(10 + t)) at step t, which smooths the fit's dependence on
    its initialization and minibatch order. The averaged network is the fit. Given
    ``X_val`` and ``y_val``, which a calibrator passes as a share of whole pairs, it
    stops when their loss under the averaged network has not improved for ``patience``
    epochs and keeps the best epoch's weights. In float64.

    Parameters
    ----------
    hidden : tuple of int, optional
        Widths of the hidden layers.
    knots : int, optional
        The number of logistic steps in z.
    width : float, optional
        The steps' width h, in units of z.
    epochs : int, optional
        The most passes over the data.
    batch_size : int, optional
        Rows per minibatch.
    learning_rate : float, optional
        AdamW's step size.
    weight_decay : float, optional
        AdamW's decoupled weight decay.
    average : float, optional
        The decay of the weights' moving average, in [0, 1).
    patience : int, optional
        Epochs without improvement of the held-out loss before stopping.
    validation_fraction : float, optional
        The share of calibration pairs a calibrator holds out for the stopping.
    random_state : int, optional
        The seed of the initialization and the minibatch order; a calibrator sets it
        from its ``rng`` when None.

    Notes
    -----
    The cost is at most epochs · N / batch_size steps for N rows (five per calibration
    pair), each of cost O(batch_size · Σ widths²). The design and its settings come from
    ``notes/experiments/2026-12-07-net-regularization``, where the averaging divided the
    spread of Ĝ over initializations by about 4 (DECISIONS #68).

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import NeuralMonotone
    >>> calibrator = fab.Calibrator(method="pvalue", estimator=NeuralMonotone(epochs=20))
    """

    def __init__(
        self,
        *,
        hidden: tuple[int, ...] = (64, 64),
        knots: int = 16,
        width: float = 0.25,
        epochs: int = 40,
        batch_size: int = 1024,
        learning_rate: float = 3e-3,
        weight_decay: float = 1e-4,
        average: float = 0.99,
        patience: int = 5,
        validation_fraction: float = 0.1,
        random_state: int | None = None,
    ):
        self.hidden = hidden
        self.knots = knots
        self.width = width
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.average = average
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X: Any, y: Any, *, X_val: Any = None, y_val: Any = None) -> "NeuralMonotone":
        """Fit to features (τ, θ) of shape (N, 1 + p) and labels 1{t ≥ τ} of shape (N,)."""
        import torch

        sizes = {"knots": self.knots, "epochs": self.epochs, "batch_size": self.batch_size}
        sizes |= {"patience": self.patience}
        sizes |= {f"hidden[{i}]": width for i, width in enumerate(self.hidden)}
        for name, size in sizes.items():
            positive_int(name, size)
        if not 0 <= self.average < 1:
            raise ValueError(f"average must be in [0, 1), got {self.average!r}")
        features, labels = self._data("X", X, "y", y)
        held = None if X_val is None else self._data("X_val", X_val, "y_val", y_val)
        # z = Φ⁻¹(F̂(τ)), F̂ the training cutoffs' distribution interpolated between 1,001
        # quantiles, raised by 10⁻¹² per point so that ties still give an increasing map
        grid = np.quantile(features[:, 0], np.linspace(0, 1, 1001))
        self.cutoff_points_ = np.maximum.accumulate(grid + np.arange(1001) * 1e-12)
        self.scaler_ = StandardScaler().fit(features[:, 1:])
        z, theta = self._inputs(features)
        self.knots_ = torch.from_numpy(np.quantile(z.numpy(), np.linspace(0.02, 0.98, self.knots)))
        targets = torch.from_numpy(labels)
        widths = [features.shape[1] - 1, *self.hidden]
        loss = torch.nn.BCEWithLogitsLoss()
        with torch_seeded(as_rng(self.random_state)):
            layers: list[Any] = []
            for width_in, width_out in itertools.pairwise(widths):
                layers += [torch.nn.Linear(width_in, width_out), torch.nn.Tanh()]
            output = torch.nn.Linear(widths[-1], 2 + self.knots)
            trained = torch.nn.Sequential(*layers, output).double()
            self.network_ = copy.deepcopy(trained)
            optimizer = torch.optim.AdamW(
                trained.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
            best, kept, stale, step = np.inf, None, 0, 0
            for epoch in range(self.epochs):
                self.epochs_ = epoch + 1
                for batch in torch.split(torch.randperm(len(labels)), self.batch_size):
                    optimizer.zero_grad()
                    logits = self._logit(trained, z[batch], theta[batch])
                    loss(logits, targets[batch]).backward()
                    optimizer.step()
                    step += 1
                    decay = min(self.average, (1 + step) / (10 + step))
                    pairs = zip(self.network_.parameters(), trained.parameters(), strict=True)
                    with torch.no_grad():
                        for averaged, weights in pairs:
                            averaged.mul_(decay).add_(weights, alpha=1 - decay)
                if held is None:
                    continue
                with torch.no_grad():
                    held_z, held_theta = self._inputs(held[0])
                    logits = self._logit(self.network_, held_z, held_theta)
                    value = float(loss(logits, torch.from_numpy(held[1])))
                if value < best - 1e-6:
                    best, stale = value, 0
                    kept = copy.deepcopy(self.network_.state_dict())
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
            if kept is not None:
                self.network_.load_state_dict(kept)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """The probabilities of the labels 0 and 1, 1 − Ĝ and Ĝ, shape (N, 2)."""
        import torch

        features = as_parameters("X", X)
        z, theta = self._inputs(features)
        # in blocks of one size, zero-padded: a matrix product's rounding depends on its
        # shape, so a row's Ĝ would otherwise change with the rows evaluated beside it
        block = _BLOCK_ROWS
        padding = -len(features) % block
        z = torch.nn.functional.pad(z, (0, padding))
        theta = torch.nn.functional.pad(theta, (0, 0, 0, padding))
        with torch.no_grad():
            g = torch.cat(
                [
                    torch.sigmoid(self._logit(self.network_, z_part, theta_part))
                    for z_part, theta_part in zip(
                        torch.split(z, block), torch.split(theta, block), strict=True
                    )
                ]
            )
        survival = g[: len(features)].numpy()
        return np.column_stack([1 - survival, survival])

    def _data(self, x_name: str, X: Any, y_name: str, y: Any) -> tuple[FloatArray, FloatArray]:
        features = as_parameters(x_name, X)
        if features.shape[1] < 2:
            raise ValueError(f"{x_name} must have the cutoff and at least one parameter column")
        labels = as_float64(y_name, y)
        if labels.shape != (len(features),) or not np.isin(labels, (0.0, 1.0)).all():
            raise ValueError(f"{y_name} must be {len(features)} labels, each 0 or 1")
        return features, labels

    def _inputs(self, features: FloatArray) -> tuple[Any, Any]:
        import torch

        levels = np.interp(features[:, 0], self.cutoff_points_, np.linspace(0, 1, 1001))
        # clipped so that the extreme cutoffs map to finite z, ±3.3
        z = special.ndtri(np.clip(levels, 5e-4, 1 - 5e-4))
        theta = self.scaler_.transform(features[:, 1:])
        return torch.from_numpy(z), torch.from_numpy(theta)

    def _logit(self, network: Any, z: Any, theta: Any) -> Any:
        import torch

        softplus = torch.nn.functional.softplus
        out = network(theta)
        steps = torch.sigmoid((z[:, None] - self.knots_) / self.width)
        return out[:, 0] - softplus(out[:, 1]) * z - (softplus(out[:, 2:]) * steps).sum(dim=1)
