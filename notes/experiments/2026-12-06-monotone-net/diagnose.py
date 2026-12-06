"""Where is e1's MonotoneNet biased (issue #30)? Its "pvalue" sets under-cover at 0.68
and over-cover at 0.95 on the continuous models (notes/experiments/2026-12-06-smooth-
pvalue). This measures its estimate Ĝ(τ ∣ θ) against the exact survival function
G(τ ∣ θ) = P(Λ ≥ τ ∣ θ) at the exact u-quantiles of the statistic's law, τ = F⁻¹(u),
where G = 1 − u, for u = 0.025, 0.05, ..., 0.975, at every θ of the coverage grid.

Per example and variant: the proposal-weighted mean over θ, and the mean over the
five seeds, of Ĝ − G at each u (the bias), and of |Ĝ − G| (the error). Seeding as in
tests/exact_coverage.py, n = 10,000.

Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import fabulous as fab
from tests import exact_coverage as ec

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-06-smooth-pvalue"))
import net
from run import mlp

HERE = Path(__file__).parent

U = np.arange(1, 40) / 40
VARIANTS = {
    "default": lambda: None,
    "convex": lambda: net.MonotoneNet("convex"),
    "both": lambda: net.MonotoneNet("both"),
    "sigmoid": lambda: net.MonotoneNet("sigmoid"),
    # round 2: training rather than shape
    "no_decay": lambda: net.MonotoneNet("convex", weight_decay=0.0),
    "longer": lambda: net.MonotoneNet("convex", epochs=200, patience=20),
    "longer_no_decay": lambda: net.MonotoneNet("convex", epochs=200, patience=20, weight_decay=0.0),
    # round 4: the cutoff's scale, and e2's MLP (smooth, not monotone) for comparison
    "standardized": lambda: net.MonotoneNet("convex", gaussianize=False),
    "mlp": lambda: mlp(),
    # round 5: the exact survival function as soft labels (the law is set in one())
    "exact_labels": lambda: net.ExactLabels(),
    "exact_sigmoid": lambda: net.ExactLabels(basis="sigmoid"),
    "exact_both": lambda: net.ExactLabels(basis="both"),
    "exact_longer": lambda: net.ExactLabels(epochs=200, patience=20),
    "exact_wide": lambda: net.ExactLabels(hidden=256),
    # round 3: resolution in z
    "knots64": lambda: net.MonotoneNet("convex", knots=64),
    "knots64_narrow": lambda: net.MonotoneNet("convex", knots=64, width=0.08),
    "knots64_narrow_longer": lambda: net.MonotoneNet(
        "convex", knots=64, width=0.08, epochs=200, patience=20
    ),
}
ROUND = sys.argv[1:] or list(VARIANTS)


def one(job):
    name, variant, seed = job
    model, statistic_name, grid = ec.example(name)
    statistic = fab.Statistic(lambda x, theta: model.evaluate(x, theta, statistic=statistic_name))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        estimator = VARIANTS[variant]()
        if variant.startswith("exact"):
            estimator.law = lambda theta: model.law(theta, statistic=statistic_name)
        calibrator = ec.fit(model, statistic, 10_000, seed, estimator=estimator)
    tau = model.law(grid, statistic=statistic_name).ppf(U)
    estimate = calibrator._pvalues_at(tau.T, grid).T
    weights = np.exp(model.prior.log_prob(grid))
    weights /= weights.sum()
    difference = estimate - (1 - U)
    return {
        "example": name,
        "variant": variant,
        "seed": seed,
        "bias": (weights @ difference).tolist(),
        "error": (weights @ np.abs(difference)).tolist(),
    }


if __name__ == "__main__":
    jobs = [
        (name, variant, seed)
        for name in ("gaussian", "heteroscedastic")
        for variant in ROUND
        for seed in ec.SEEDS
    ]
    with Pool(4) as pool:
        records = pool.map(one, jobs)
    with (HERE / "diagnose.jsonl").open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    for name in ("gaussian", "heteroscedastic"):
        for variant in ROUND:
            rows = [r for r in records if r["example"] == name and r["variant"] == variant]
            bias = np.mean([r["bias"] for r in rows], axis=0)
            error = np.mean([r["error"] for r in rows], axis=0)
            print(name, variant)
            for u, b, e in zip(U, bias, error, strict=True):
                print(f"  u={u:.3f}  G={1 - u:.3f}  bias={b:+.4f}  error={e:.4f}")
