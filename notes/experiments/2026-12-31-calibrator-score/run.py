"""Issue #234: does a pinball loss on held-out pairs order calibration learners as their exact
local coverage error does? README.md gives the design.

Fits every learner on the same pairs and saves, for each case and seed, the critical values
at the held-out pairs and the exact coverage on the case's grid, as <output>/<case>-<seed>.npz.
Files already there are skipped. `analyze.py` reads them.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python notes/experiments/2026-12-31-calibrator-score/run.py
    <output> [--part learners|sizes] [--seeds 5] [--cases ...] [--processes 2]
"""

import argparse
import multiprocessing
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile, boosting_quantile
from tests import exact_coverage as ec

LEVELS = np.array([0.68, 0.9, 0.95])
CASES = (
    "gaussian",
    "heteroscedastic",
    "heteroscedastic_2d",
    "counting",
    "proportional",
    "scale",
    "step",
    "edge",
)
CALIBRATION, HELD_OUT = 8_000, 10_000
SIZES = (1_000, 2_000, 4_000, 8_000, 16_000)


def learners():
    quantile = {
        "network": NeuralQuantile(),
        "network, 10 epochs": NeuralQuantile(epochs=10),
        "network, 8 wide": NeuralQuantile(hidden=(8, 8)),
        "network, rate 0.01": NeuralQuantile(learning_rate=1e-2),
        "boosting": boosting_quantile(),
        "boosting, leaves of 10": boosting_quantile(min_samples_leaf=10, early_stopping=False),
        "boosting, leaves of 500": boosting_quantile(min_samples_leaf=500),
        "boosting, 20 trees": boosting_quantile(max_iter=20),
        "gradient boosting": GradientBoostingRegressor(loss="quantile", max_depth=2),
        "linear": QuantileRegressor(alpha=0.0),
        "splines": make_pipeline(
            SplineTransformer(n_knots=8, include_bias=False), QuantileRegressor(alpha=0.0)
        ),
    }
    return {
        **{name: {"method": "quantile", "estimator": each} for name, each in quantile.items()},
        "pvalue": {"method": "pvalue"},
        "partition": {"method": "partition"},
        "marginal": {"method": "marginal_conformal"},
    }


def example(name):
    if name == "proportional":
        # the critical value is (1 + θ) q, linear in θ, over a factor 10
        model = ec.ScaledNoise(lambda theta: np.sqrt(1 + theta), 0, 9)
        return model, None, np.linspace(0, 9, 200)[:, None]
    return ec.example(name)


def fit_and_measure(name, options, pairs, held_out, seed):
    model, statistic_name, grid = example(name)
    statistic = model.statistic(statistic_name)
    calibrator = fab.Calibrator(statistic, levels=LEVELS, random_state=seed, **options)
    calibrator.fit(*pairs)
    if name == "counting":
        coverage = ec._count_coverage(calibrator, model, grid, LEVELS)
    else:
        coverage = ec.law_coverage(
            model.law(grid, statistic=statistic_name), calibrator.critical_values(grid, LEVELS)
        )
    return calibrator.critical_values(held_out[0], LEVELS), coverage


def run(job):
    output, part, name, seed = job
    path = Path(output) / f"{part}-{name}-{seed}.npz"
    if path.exists():
        return
    torch.set_num_threads(1)
    warnings.simplefilter("ignore", fab.CalibrationWarning)
    warnings.simplefilter("ignore", fab.GridWarning)
    model, statistic_name, grid = example(name)
    statistic = model.statistic(statistic_name)
    rng = np.random.default_rng([234, seed])
    most = max(CALIBRATION, *SIZES) if part == "sizes" else CALIBRATION
    theta = model.prior.sample(most, rng=rng)
    x = model.simulate(theta, rng=rng)
    held_theta = model.prior.sample(HELD_OUT, rng=rng)
    held_x = model.simulate(held_theta, rng=rng)
    if part == "learners":
        fits = {key: (options, most) for key, options in learners().items()}
    else:
        fits = {str(n): ({"method": "quantile"}, n) for n in SIZES}
    results = {
        key: fit_and_measure(name, options, (theta[:n], x[:n]), (held_theta, held_x), seed)
        for key, (options, n) in fits.items()
    }
    weights = np.exp(model.prior.log_prob(grid))
    np.savez(
        path,
        names=np.array(list(results)),
        cutoffs=np.stack([cutoffs for cutoffs, _ in results.values()]),
        coverage=np.stack([coverage for _, coverage in results.values()]),
        weights=weights / weights.sum(),
        calibration=statistic.paired(theta, x),
        held_out=statistic.paired(held_theta, held_x),
    )
    print(path.name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--part", choices=("learners", "sizes"), default="learners")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    jobs = [
        (args.output, args.part, name, seed) for seed in range(args.seeds) for name in args.cases
    ]
    with multiprocessing.get_context("spawn").Pool(args.processes) as pool:
        pool.map(run, jobs, chunksize=1)


if __name__ == "__main__":
    main()
