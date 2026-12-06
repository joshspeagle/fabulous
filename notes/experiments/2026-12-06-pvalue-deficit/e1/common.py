"""Shared machinery of experiment e1 (issue #104): variants of the "pvalue" calibrator and
their exact local coverage on the examples of e3 of
notes/experiments/2026-12-05-calibrators.

A variant is the package's "pvalue" calibrator with one thing changed: the learner
(passed through `estimator=`), the number of cutoffs per pair (the module constant
`_CUTOFFS`, patched for the fit), or the rule that draws them (`augment`, patched). The
calibration sets, the evaluation grid and the exact coverage are those of
`tests/exact_coverage.py`, imported, so the "pvalue" and "quantile" baselines reproduce
that e3 to the digit. Run from the repository root with PYTHONPATH=src:. .
"""

import time
import warnings
from contextlib import contextmanager

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import fabulous as fab
from fabulous.calibration import _methods
from fabulous.calibration.backends import boosting_monotone
from tests import exact_coverage as cases

LEVELS = cases.LEVELS
N = 10_000
SEEDS = (0, 1, 2, 3, 4)


def global_augment(theta, t, rng):
    # cutoffs drawn from all finite statistics, never pair i's own
    finite = np.flatnonzero(np.isfinite(t))
    k = _methods._CUTOFFS
    picks = finite[rng.integers(0, len(finite) - 1, size=(len(t), k))]
    return np.where(picks == np.arange(len(t))[:, None], finite[-1], picks)


def strata_augment(theta, t, rng):
    # one cutoff from each of K equal strata of the sorted statistics of the 50 nearest
    # neighbors in θ (pair i excluded): the neighborhood's quantiles spread over (0, 1)
    k = _methods._CUTOFFS
    finite = np.flatnonzero(np.isfinite(t))
    z = StandardScaler().fit_transform(theta)
    m = _methods._NEIGHBORS + 1
    neighbors = finite[NearestNeighbors(n_neighbors=m).fit(z[finite]).kneighbors(z)[1]]
    own = neighbors == np.arange(len(t))[:, None]
    own[~own.any(axis=1), -1] = True
    neighbors = neighbors[~own].reshape(len(t), m - 1)
    neighbors = np.take_along_axis(neighbors, np.argsort(t[neighbors], axis=1), axis=1)
    edges = np.linspace(0, m - 1, k + 1)
    picks = np.floor(edges[:-1] + rng.random((len(t), k)) * np.diff(edges)).astype(int)
    return np.take_along_axis(neighbors, np.minimum(picks, m - 2), axis=1)


@contextmanager
def patched(cutoffs=5, augment=None):
    old = (_methods._CUTOFFS, _methods.augment)
    _methods._CUTOFFS = cutoffs
    if augment is not None:
        _methods.augment = augment
    try:
        yield
    finally:
        _methods._CUTOFFS, _methods.augment = old


class GroupedStop(HistGradientBoostingClassifier):
    # early stopping on held-out pairs: the rows of a pair are contiguous (PValue.fit
    # builds them pair by pair), so the last 10% of rows are whole pairs, and no pair has
    # rows on both sides of the split, as the default row-wise split allows
    def fit(self, X, y, sample_weight=None):
        cut = int(len(y) * 0.9)
        cut -= cut % _methods._CUTOFFS
        return super().fit(X[:cut], y[:cut], X_val=X[cut:], y_val=y[cut:])


def grouped_stop(dim=1, **options):
    return GroupedStop(**boosting_monotone(dim, **options).get_params())


def isotonic(dim=1, **options):
    return CalibratedClassifierCV(boosting_monotone(dim, **options), method="isotonic", cv=3)


# name -> (method, learner options or None, cutoffs, augment)
VARIANTS = {
    "quantile": ("quantile", None, 5, None),
    "pvalue": ("pvalue", None, 5, None),
    # cause 1: cutoffs
    "K10": ("pvalue", None, 10, None),
    "K20": ("pvalue", None, 20, None),
    "global": ("pvalue", None, 5, global_augment),
    "strata": ("pvalue", None, 5, strata_augment),
    "strata10": ("pvalue", None, 10, strata_augment),
    # cause 2: capacity and regularization (default "estimator" goes through the
    # estimator= path; "pvalue_given" isolates that path's checks from the change)
    "pvalue_given": ("pvalue", {}, 5, None),
    "leaf10": ("pvalue", {"min_samples_leaf": 10}, 5, None),
    "leaf250": ("pvalue", {"min_samples_leaf": 250}, 5, None),
    "leaf1000": ("pvalue", {"min_samples_leaf": 1000}, 5, None),
    "leaves31": ("pvalue", {"max_leaf_nodes": 31}, 5, None),
    "noES": ("pvalue", {"early_stopping": False}, 5, None),
    "leaves7": ("pvalue", {"max_leaf_nodes": 7}, 5, None),
    "lr0.02": ("pvalue", {"learning_rate": 0.02, "max_iter": 2000}, 5, None),
    # cause 2/4: early stopping that holds out whole pairs instead of rows
    "groupES": ("pvalue", grouped_stop, 5, None),
    # cause 3: probability calibration, isotonic on 3 folds
    "isotonic": ("pvalue", isotonic, 5, None),
    # cause 4: the binning of τ, coarser and finer is impossible past 255
    "bins63": ("pvalue", {"max_bins": 63}, 5, None),
    # round 2: the cutoffs and binning once early stopping holds out whole pairs
    "groupES_K10": ("pvalue", grouped_stop, 10, None),
    "groupES_K20": ("pvalue", grouped_stop, 20, None),
    "groupES_strata": ("pvalue", grouped_stop, 5, strata_augment),
    "groupES_bins63": ("pvalue", lambda dim: grouped_stop(dim, max_bins=63), 5, None),
}


def run(name, variant, seed, extra=None):
    method, options, cutoffs, augment = extra or VARIANTS[variant]
    model, statistic_name, grid = cases.example(name)
    statistic = fab.Statistic(lambda x, th: model.evaluate(x, th, statistic=statistic_name))
    if options is None:
        estimator = None
    elif callable(options):
        estimator = options(model.theta_dim)
    else:
        estimator = boosting_monotone(model.theta_dim, **options)
    levels = LEVELS if method == "quantile" else None
    with warnings.catch_warnings(), patched(cutoffs, augment):
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        start = time.process_time()
        calibrator = cases.fit(
            model, statistic, N, seed, method=method, levels=levels, estimator=estimator
        )
        seconds = time.process_time() - start
    law = model.law(grid, statistic=statistic_name)
    cutoffs_hat = calibrator.critical_values(grid, LEVELS)
    covered = cases.law_coverage(law, cutoffs_hat)
    weights = np.exp(model.prior.log_prob(grid))
    weights = weights / weights.sum()
    record = {
        "name": name,
        "variant": variant,
        "seed": seed,
        "seconds": seconds,
        "worst": (LEVELS - covered.min(axis=0)).tolist(),
        "mean": (weights @ covered - LEVELS).tolist(),
        # roughness: mean |change in coverage| between neighboring grid points
        "rough": np.abs(np.diff(covered, axis=0)).mean(axis=0).tolist(),
    }
    inner = calibrator._method
    models = getattr(inner, "models", None) or [getattr(inner, "model", None)]
    record["iters"] = [int(getattr(m, "n_iter_", -1)) for m in models]
    if method == "pvalue":
        # Ĝ at the exact cutoff c*(θ): α where Ĝ is right there
        exact = model.critical_value(grid, LEVELS, statistic=statistic_name)
        exact = np.asarray(exact).reshape(len(grid), -1)
        g = inner._survival(exact.T.ravel(), np.tile(grid, (len(LEVELS), 1)))
        error = g.reshape(len(LEVELS), len(grid)).T - (1 - LEVELS)
        record["g_bias"] = (weights @ error).tolist()
        record["g_sd"] = np.sqrt(weights @ (error - weights @ error) ** 2).tolist()
        record["g_max"] = error.max(axis=0).tolist()
    return record, covered

