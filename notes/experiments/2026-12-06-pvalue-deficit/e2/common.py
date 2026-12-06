"""Shared pieces for the #104 verification: learners, exact coverage, set connectivity."""
import time, warnings
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import fabulous as fab
from fabulous.calibration.backends import boosting_monotone, _BOOSTING
from tests.exact_coverage import LEVELS, example, law_coverage

CUTOFFS = 5  # rows per pair in PValue.fit (_methods._CUTOFFS), consecutive


class PairHoldout(ClassifierMixin, BaseEstimator):
    """HGB monotone classifier whose early-stopping validation set is whole pairs."""
    def __init__(self, fraction=0.1, min_samples_leaf=50, random_state=None):
        self.fraction, self.min_samples_leaf, self.random_state = fraction, min_samples_leaf, random_state

    def fit(self, X, y):
        n_pairs = len(X) // CUTOFFS
        rng = np.random.default_rng(self.random_state)
        val_pairs = rng.random(n_pairs) < self.fraction
        val = np.repeat(val_pairs, CUTOFFS)
        self.model_ = boosting_monotone(X.shape[1] - 1, min_samples_leaf=self.min_samples_leaf,
                                        random_state=self.random_state)
        self.model_.fit(X[~val], y[~val], X_val=X[val], y_val=y[val])
        self.classes_ = self.model_.classes_
        self.n_iter_ = self.model_.n_iter_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def mlp(random_state=None):
    # smooth in (τ, θ); its own early stopping is off (it would also split rows)
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 64), batch_size=512,
                         max_iter=MLP_EPOCHS, early_stopping=False, tol=0, n_iter_no_change=10**9,
                         learning_rate_init=1e-3, random_state=random_state))
MLP_EPOCHS = 20


def configs(dim):
    return {
        "quantile": dict(method="quantile", levels=LEVELS),
        "pv_default": dict(method="pvalue"),
        "pv_pairval": dict(method="pvalue", estimator=PairHoldout()),
        "pv_leaf250": dict(method="pvalue", estimator=boosting_monotone(dim, min_samples_leaf=250)),
        "pv_noES": dict(method="pvalue", estimator=boosting_monotone(dim, early_stopping=False)),
        "pv_mlp": dict(method="pvalue", estimator=mlp()),
    }


def fit_one(name, config, n, seed):
    model, stat_name, grid = example(name)
    statistic = fab.Statistic(lambda x, th: model.evaluate(x, th, statistic=stat_name),
                              discrete=name == "counting")
    opts = configs(model.theta_dim)[config]
    rng = np.random.default_rng([seed, n])  # same seeding as tests/exact_coverage.fit
    theta = model.prior.sample(n, rng=rng)
    x = model.simulate(theta, rng=rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.process_time()
        cal = fab.Calibrator(statistic, **opts).fit(theta, x, rng=rng)
        cost = time.process_time() - t0
    return model, stat_name, grid, cal, cost


def n_iter(cal):
    m = getattr(cal._method, "model", None) or (cal._method.models[1] if hasattr(cal._method, "models") else None)
    return getattr(m, "n_iter_", np.nan) if m is not None else np.nan


U = (np.arange(2000) + 0.5) / 2000  # midpoint quantile levels for quadrature


def coverage(name, config, model, stat_name, grid, cal):
    """Exact coverage (m, 3) on the grid; pvalue sets are {λ : p̂(λ, θ) > α}."""
    law = model.law(grid, statistic=stat_name)
    alpha = 1 - LEVELS
    if config == "quantile":
        return law_coverage(law, cal.critical_values(grid, LEVELS))
    if name == "counting":
        k = law.support.shape[1]
        p = cal._method.pvalues(law.support.ravel(), np.repeat(grid, k, axis=0)).reshape(-1, 1, k)
        return (law.pmf[:, None] * (p > alpha[:, None])).sum(axis=2)
    if config != "pv_mlp":
        return law_coverage(law, cal.critical_values(grid, LEVELS))
    # non-monotone learner: P(p̂(Λ;θ) > α) by midpoint quadrature over the law's quantiles
    lam = law.ppf(U)
    return quad(cal, grid, lam, alpha)


def quad(cal, grid, lam, alpha):
    m, k = lam.shape
    p = cal._method.pvalues(lam.ravel(), np.repeat(grid, k, axis=0)).reshape(m, k)
    return np.stack([(p > a).mean(axis=1) for a in alpha], axis=1)


def runs(inside):
    # number of maximal runs of True along the last axis
    padded = np.concatenate([np.zeros(inside.shape[:-1] + (1,), bool), inside], axis=-1)
    return (np.diff(padded.astype(np.int8), axis=-1) == 1).sum(axis=-1)
