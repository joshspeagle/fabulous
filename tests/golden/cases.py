"""Golden outputs of the legacy `lf2i` 0.4.2 code on fixed, seeded inputs.

Run `python tests/golden/cases.py` from the repository root to record them, once, on the
commit that merged `lf2i` 0.4.2; rerun only with a decision that says why.
"""

import hashlib
import json
import pathlib
import subprocess

import numpy as np
from sklearn.linear_model import LinearRegression

HERE = pathlib.Path(__file__).parent
OUTPUTS, MANIFEST = HERE / "legacy_outputs.npz", HERE / "manifest.json"
SEED = 20261205
# relative and absolute, for float outputs: deterministic float64 arithmetic (test-plan §5)
TOLERANCE = 1e-12
PRIOR_SCALE, NOISE = 2.0, 0.5
PRECISION = 1 / PRIOR_SCALE**2 + 1 / NOISE**2

# Outputs whose fabulous counterpart is meant to differ, keyed by output name, and the
# computations of test-plan §5 that are not compared, with the decision behind each.
_NEGATED = "S1: fabulous negates the legacy orientation (larger means less agreement)"
_RATIO = (
    f"{_NEGATED}; D-20: legacy computes log(exp(a) / exp(b)), "
    "equal to a - b at these moderate values"
)
DIFFERENCES = {
    "posterior_pairs": _NEGATED,
    "posterior_grid": _NEGATED,
    "posterior_prior_ratio_pairs": _RATIO,
    "posterior_prior_ratio_grid": _RATIO,
    "neyman_critical_right": (
        "S1: fabulous accepts only lambda <= c; "
        "compare after negating the statistic and the critical values"
    ),
    "waldo_2d_grid": (
        "legacy layout (n_obs * n_grid, 1), observation-major; fabulous returns (n_obs, n_grid)"
    ),
    "neyman_pvalues": (
        "spec §1: legacy accepts p >= alpha, fabulous p > alpha; "
        "equal unless a p-value equals alpha"
    ),
}
NOT_COMPARED = {
    "ACORE maximum": "S5: maximum over a reference set replaces the optimizer",
    "CatBoost calibrators": "S6, DECISIONS #7: CatBoost is an optional back end",
    "power regression": "DECISIONS #7, spec §10.3",
}


class _GaussianPosterior:
    # conjugate posterior of X ~ N(theta, NOISE^2), theta ~ N(0, PRIOR_SCALE^2); the
    # trainer methods satisfy lf2i's AbstractNeuralPosteriorTrainer protocol
    def append_simulations(self, *args):
        return self

    def train(self):
        return self

    def build_posterior(self):
        return self

    def log_prob(self, theta, x):
        import torch

        mean = (x.reshape(-1)[0] / NOISE**2) / PRECISION
        return torch.distributions.Normal(mean, PRECISION**-0.5).log_prob(theta.reshape(-1))


class _Linear:
    def __init__(self, slope, intercept):
        self.slope, self.intercept = slope, intercept

    def predict(self, X):
        return self.slope * np.asarray(X)[:, 0] + self.intercept


def _trained(statistic):
    statistic._estimator_trained["posterior"] = True
    return statistic


def _waldo(cls, dim):
    return cls(
        estimator=LinearRegression(),
        poi_dim=dim,
        estimation_method="prediction",
        cond_variance_estimator=LinearRegression(),
        verbose=False,
    )


def _mask(indices, size):
    mask = np.zeros((len(indices), size), dtype=bool)
    for row, idx in enumerate(indices):
        mask[row, idx] = True
    return mask


def digest(array):
    header = f"{array.dtype.str}{array.shape}".encode()
    return hashlib.sha256(header + np.ascontiguousarray(array).tobytes()).hexdigest()


def inputs():
    """Return a dict of the seeded inputs of every recorded computation, in draw order."""
    rng = np.random.default_rng(SEED)
    data = {"grid_1d": np.linspace(-3, 3, 61).reshape(-1, 1)}
    data["mean_1d"], data["var_1d"] = rng.normal(size=8), rng.uniform(0.2, 2.0, size=8)
    data["theta_1d"] = rng.normal(size=8)
    g = np.linspace(-2, 2, 11)
    data["grid_2d"] = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    data["means_2d"] = rng.normal(size=(5, 1, 2))
    a = rng.normal(size=(5, 2, 2))
    data["covs_2d"] = a @ a.transpose(0, 2, 1) + 0.5 * np.eye(2)
    data["theta_2d"] = rng.normal(size=(5, 2))
    data["x"], data["theta"] = rng.normal(size=(6, 1)), rng.normal(size=(6, 1))
    data["t"] = rng.normal(size=(4, 61))
    data["critical"], data["p"] = rng.normal(size=61), rng.uniform(size=(4, 61))
    data["calib_theta"], data["calib_x"] = rng.normal(size=(200, 1)), rng.normal(size=(200, 1))
    data["conformal_x"] = rng.normal(size=(3, 1))
    return data


def compute():
    """Return a dict of output name -> array: every recorded legacy output."""
    # the legacy code and PyTorch are imported here, so that inputs() and the recorded
    # outputs serve the comparisons of the new code without the legacy extra
    import torch

    from lf2i.confidence_regions.neyman_inversion import compute_confidence_regions
    from lf2i.test_statistics import SqrtWaldo, Waldo
    from lf2i.test_statistics.posterior import Posterior, PosteriorPriorRatio
    from lf2i.utils.other_methods import split_conformal_prediction_sets

    data = inputs()
    out = {}

    grid_1d, mean_1d, var_1d = data["grid_1d"], data["mean_1d"], data["var_1d"]
    for name, cls in (("waldo", Waldo), ("sqrt_waldo", SqrtWaldo)):
        statistic = _waldo(cls, 1)
        out[f"{name}_1d_pairs"] = statistic._compute(
            data["theta_1d"], mean_1d, var_1d, "critical_values"
        )
        out[f"{name}_1d_grid"] = statistic._compute(grid_1d, mean_1d, var_1d, "confidence_sets")

    means_2d, covs_2d = list(data["means_2d"]), list(data["covs_2d"])
    statistic = _waldo(Waldo, 2)
    out["waldo_2d_pairs"] = statistic._compute(
        data["theta_2d"], means_2d, covs_2d, "critical_values"
    )
    out["waldo_2d_grid"] = statistic._compute(data["grid_2d"], means_2d, covs_2d, "confidence_sets")

    x, theta = torch.as_tensor(data["x"]), torch.as_tensor(data["theta"])
    grid = torch.as_tensor(grid_1d)
    prior = torch.distributions.Normal(torch.tensor(0.0, dtype=torch.float64), PRIOR_SCALE)
    for name, statistic in (
        ("posterior", Posterior(poi_dim=1, estimator=_GaussianPosterior(), n_jobs=1)),
        (
            "posterior_prior_ratio",
            PosteriorPriorRatio(poi_dim=1, prior=prior, estimator=_GaussianPosterior(), n_jobs=1),
        ),
    ):
        statistic = _trained(statistic)
        out[f"{name}_pairs"] = statistic.evaluate(theta, x, mode="critical_values")
        out[f"{name}_grid"] = statistic.evaluate(grid, x, mode="confidence_sets")

    for side in ("left", "right"):
        out[f"neyman_critical_{side}"] = _mask(
            compute_confidence_regions(
                "critical-values",
                data["t"],
                grid_1d,
                data["critical"],
                None,
                None,
                side,
                1,
                return_indices=True,
            ),
            len(grid_1d),
        )
    out["neyman_pvalues"] = _mask(
        compute_confidence_regions(
            "p-values", None, grid_1d, None, data["p"], 0.1, None, 1, return_indices=True
        ),
        len(grid_1d),
    )

    mean_model = _Linear(0.8, 0.1)  # conditional mean, linear in x
    log_var_model = _Linear(0.3, -0.5)  # log variance, linear in x, so each row differs
    out["split_conformal_bounds"] = split_conformal_prediction_sets(
        mean_model,
        log_var_model,
        data["conformal_x"],
        grid_1d.reshape(-1),
        confidence_level=0.9,
        param_dim=1,
        T_prime=(data["calib_theta"], data["calib_x"]),
    )
    return {name: np.asarray(value) for name, value in out.items()}


def record():
    # refuse to stamp outputs of modified legacy code as lf2i 0.4.2
    if subprocess.run(
        ["git", "diff", "--quiet", "upstream-0.4.2", "--", "src/lf2i"], cwd=HERE
    ).returncode:
        raise SystemExit("src/lf2i differs from tag upstream-0.4.2; not recording")
    outputs = compute()
    np.savez_compressed(OUTPUTS, **outputs)
    manifest = {
        "source": "lf2i 0.4.2 (tag upstream-0.4.2) merged into fabulous",
        "seed": SEED,
        "tolerance": TOLERANCE,
        "outputs": {
            name: {
                "dtype": str(v.dtype),
                "sha256": digest(v),
                **({"difference": DIFFERENCES[name]} if name in DIFFERENCES else {}),
            }
            for name, v in sorted(outputs.items())
        },
        "not_compared": NOT_COMPARED,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    record()
