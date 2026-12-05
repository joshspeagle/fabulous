"""Fixed, seeded inputs and the legacy `lf2i` 0.4.2 computations recorded as golden outputs."""

import numpy as np
import torch
from sklearn.linear_model import LinearRegression

from lf2i.confidence_regions.neyman_inversion import compute_confidence_regions
from lf2i.test_statistics import SqrtWaldo, Waldo
from lf2i.test_statistics._base import TestStatistic
from lf2i.test_statistics.posterior import Posterior, PosteriorPriorRatio
from lf2i.utils.other_methods import split_conformal_prediction_sets

SEED = 20261205
PRIOR_SCALE, NOISE = 2.0, 0.5


class _GaussianPosterior:
    # conjugate posterior of X ~ N(theta, NOISE^2), theta ~ N(0, PRIOR_SCALE^2), in the legacy log_prob signature
    def log_prob(self, theta, x):
        precision = 1 / PRIOR_SCALE**2 + 1 / NOISE**2
        mean = (x.reshape(-1)[0] / NOISE**2) / precision
        return torch.distributions.Normal(mean, precision**-0.5).log_prob(theta.reshape(-1))


class _Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def _posterior_statistic(cls, **kwargs):
    # bypass the constructors' trainer checks: the recorded computation is evaluation, not training
    statistic = cls.__new__(cls)
    TestStatistic.__init__(statistic, acceptance_region="right", estimation_method="posterior")
    statistic.poi_dim = statistic.param_dim = 1
    statistic.estimator = _GaussianPosterior()
    statistic.posterior_kwargs = {}
    statistic.n_jobs = 1
    statistic._estimator_trained = {"posterior": True}
    for name, value in kwargs.items():
        setattr(statistic, name, value)
    return statistic


def _waldo(cls, dim):
    statistic = cls(estimator=LinearRegression(), poi_dim=dim, estimation_method="prediction",
                    cond_variance_estimator=LinearRegression(), verbose=False)
    statistic._estimator_trained = {"conditional_mean": True, "conditional_variance": True}
    return statistic


def _mask(indices, size):
    return np.stack([np.isin(np.arange(size), idx) for idx in indices])


def compute():
    """Return a dict of name -> float64 array: every recorded legacy output."""
    rng = np.random.default_rng(SEED)
    out = {}

    grid_1d = np.linspace(-3, 3, 61).reshape(-1, 1)
    mean_1d, var_1d = rng.normal(size=8), rng.uniform(0.2, 2.0, size=8)
    theta_1d = rng.normal(size=8)
    for name, cls in (("waldo", Waldo), ("sqrt_waldo", SqrtWaldo)):
        statistic = _waldo(cls, 1)
        out[f"{name}_1d_pairs"] = statistic._compute(theta_1d, mean_1d, var_1d, "critical_values")
        out[f"{name}_1d_grid"] = statistic._compute(grid_1d, mean_1d, var_1d, "confidence_sets")

    g = np.linspace(-2, 2, 11)
    grid_2d = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    means_2d = [rng.normal(size=(1, 2)) for _ in range(5)]
    covs_2d = []
    for _ in range(5):
        a = rng.normal(size=(2, 2))
        covs_2d.append(a @ a.T + 0.5 * np.eye(2))
    theta_2d = rng.normal(size=(5, 2))
    statistic = _waldo(Waldo, 2)
    out["waldo_2d_pairs"] = statistic._compute(theta_2d, means_2d, covs_2d, "critical_values")
    out["waldo_2d_grid"] = statistic._compute(grid_2d, means_2d, covs_2d, "confidence_sets")

    x = torch.as_tensor(rng.normal(size=(6, 1)))
    theta = torch.as_tensor(rng.normal(size=(6, 1)))
    grid = torch.as_tensor(grid_1d)
    prior = torch.distributions.Normal(torch.tensor(0.0, dtype=torch.float64), PRIOR_SCALE)
    for name, statistic in (("posterior", _posterior_statistic(Posterior)),
                            ("posterior_prior_ratio", _posterior_statistic(PosteriorPriorRatio, prior=prior))):
        out[f"{name}_pairs"] = statistic.evaluate(theta, x, mode="critical_values")
        out[f"{name}_grid"] = statistic.evaluate(grid, x, mode="confidence_sets")

    t = rng.normal(size=(4, 61))
    critical = rng.normal(size=61)
    p = rng.uniform(size=(4, 61))
    for side in ("left", "right"):
        out[f"neyman_critical_{side}"] = _mask(compute_confidence_regions(
            "critical-values", t, grid_1d, critical, None, None, side, 1, return_indices=True), 61)
    out["neyman_pvalues"] = _mask(compute_confidence_regions(
        "p-values", None, grid_1d, None, p, 0.1, None, 1, return_indices=True), 61)

    calib_theta, calib_x = rng.normal(size=(200, 1)), rng.normal(size=(200, 1))
    out["split_conformal_bounds"] = split_conformal_prediction_sets(
        _Constant(0.3), _Constant(-0.2), rng.normal(size=(3, 1)), grid_1d.reshape(-1),
        confidence_level=0.9, param_dim=1, T_prime=(calib_theta, calib_x))
    return {name: np.asarray(value, dtype=np.float64) for name, value in out.items()}
