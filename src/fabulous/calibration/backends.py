"""Calibration learners: gradient boosting, neural quantile regression, a neural
classifier monotone in the cutoff, and CatBoost behind an optional extra."""

from typing import Any

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from fabulous._arrays import import_extra, positive_int
from fabulous.calibration._networks import NeuralMonotone, NeuralQuantile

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

# CatBoost's names for its logging option, of which it accepts only one
_LOGGING = ("verbose", "silent", "logging_level", "verbose_eval")


def boosting_quantile(**options: Any) -> HistGradientBoostingRegressor:
    """Scikit-learn's gradient boosting quantile regression, a fast ``"quantile"`` learner.

    An unfitted ``HistGradientBoostingRegressor`` minimizing the pinball loss
    ρ_q(t − f(θ)) = max(q (t − f), (q − 1)(t − f)), with learning rate 0.05, at most 500
    iterations with early stopping (20 rounds, 10% validation), at most 15 leaves and at
    least 50 samples per leaf. A calibrator clones it for each of its levels and sets
    q, its ``quantile``, to the level.

    Parameters
    ----------
    **options
        Options of ``HistGradientBoostingRegressor``, which replace the setting above,
        the loss included. A calibrator seeds the learner unless
        ``random_state`` is given.

    Returns
    -------
    sklearn.ensemble.HistGradientBoostingRegressor
        The unfitted regressor, at q = 0.5 until a calibrator sets its level.

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import boosting_quantile
    >>> smoother = boosting_quantile(min_samples_leaf=500)
    >>> calibrator = fab.Calibrator(levels=0.9, estimator=smoother)
    """
    options = {"loss": "quantile", "quantile": 0.5, **_BOOSTING, **options}
    return HistGradientBoostingRegressor(**options)


def boosting_monotone(dim: int, **options: Any) -> HistGradientBoostingClassifier:
    """A gradient boosting classifier monotone in τ, for ``"pvalue"``.

    An unfitted ``HistGradientBoostingClassifier`` that estimates
    Ĝ(τ ∣ θ) = P(T ≥ τ ∣ θ) from the features (τ, θ), with the monotone constraint −1
    on τ, so the sets are nested in the level, in the setting of `boosting_quantile`.
    scikit-learn places the constraint by column, so it needs the number of columns of
    the calibration parameters: p, or p + q with q nuisances under ``nuisance="max"``,
    which a calibrator checks before it evaluates the statistic. A calibrator holds out
    its early-stopping share of whole calibration pairs, drawn from its rng, and passes
    them as ``X_val`` and ``y_val``, for this learner and for any unwrapped
    ``HistGradientBoostingClassifier`` given as ``estimator``: each pair gives several
    rows that share its statistic, so a split of rows would leak.

    Parameters
    ----------
    dim : int
        The number of columns of the calibration parameters, at least 1.
    **options
        Options of ``HistGradientBoostingClassifier``, which replace the setting above,
        the constraint included. A calibrator seeds the learner unless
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


def catboost_quantile(**options: Any) -> Any:
    """CatBoost quantile regression of the statistic on θ, for ``method="quantile"``.

    An unfitted ``catboost.CatBoostRegressor`` minimizing the pinball loss
    ρ_q(t − f(θ)) = max(q (t − f), (q − 1)(t − f)) over oblivious trees, its loss
    ``"Quantile:alpha=0.5"`` until a calibrator, which clones it for each of its levels,
    sets q to the level.

    Parameters
    ----------
    **options
        CatBoost's options, which replace its defaults (1,000 iterations, depth 6) and
        the silent logging set here. A calibrator seeds the learner unless
        ``random_state`` or ``random_seed`` is given.

    Returns
    -------
    catboost.CatBoostRegressor

    Examples
    --------
    >>> import fabulous as fab
    >>> from fabulous.calibration.backends import catboost_quantile
    >>> estimator = catboost_quantile()  # doctest: +SKIP
    >>> calibrator = fab.Calibrator(levels=[0.68, 0.95], estimator=estimator)  # doctest: +SKIP
    """
    catboost = import_extra("catboost", "CatBoost", "fabulous-sbi[catboost]")
    options = {"loss_function": "Quantile:alpha=0.5", **options}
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
        learner unless ``random_state`` or ``random_seed`` is given.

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
    catboost = import_extra("catboost", "CatBoost", "fabulous-sbi[catboost]")
    options = {"monotone_constraints": "0:-1", **options}
    return catboost.CatBoostClassifier(**_catboost_options(options))
