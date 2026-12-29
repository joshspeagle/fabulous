"""Issue #202: the exact local coverage of "quantile" and "quantile_conformal" with their
learners fitted to the standardized statistic (the target "present") and to its normal
scores ("normal_scores"). README.md gives the design, which is fixed here before the run.

Appends one JSON line for each fit to run.jsonl, and skips the fits already there. The two
targets of a comparison share the calibration pairs, the folds and the learners' seeds.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> [--design full|reduced]
    [--processes 4] [--seeds 10] [--names ...] [--methods ...] [--sizes ...]
    [--learners ...] [--output run.jsonl] [--dry-run]
"""

import argparse
import json
import multiprocessing
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import QuantileRegressor

import fabulous as fab
from fabulous.calibration._quantile import NormalScores, Quantile, Standardized
from fabulous.calibration.backends import boosting_quantile
from tests import exact_coverage as ec

HERE = Path(__file__).parent
KEYS = ("name", "method", "n", "learner", "target", "seed")
TARGETS = {"present": Standardized, "normal_scores": NormalScores}
LEARNERS = {
    "network": lambda: None,
    "linear": lambda: QuantileRegressor(alpha=0.0),
    "boosting": boosting_quantile,
}
METHODS = ("quantile", "quantile_conformal")
# the cases of the learners other than the network, all with 10,000 pairs
OTHER_CASES = ("gaussian", "heteroscedastic", "counting", "scale", "proportional")
OBSERVATIONS = 500  # for the mean size of the sets


def example(name):
    if name == "proportional":
        # s(θ)² = 1 + θ, so ĉ_α(θ) = (1 + θ) q_α, q_α the quantile of χ²₁: linear in θ,
        # and its scale varies by a factor 10
        model = ec.ScaledNoise(lambda theta: np.sqrt(1 + theta), 0, 9)
        return model, None, np.linspace(0, 9, 200)[:, None]
    return ec.example(name)


def jobs(design, seeds):
    # the reduced design leaves out "quantile_conformal" with 50,000 pairs, 0.4 of the full
    # cost, and with the learners other than the network
    # each seed is complete before the next one starts, so a run that stops early
    # holds a balanced comparison
    for seed in range(seeds):
        for n in ec.SIZES:
            for name in ec.EXAMPLES + ec.HARD:
                for method in METHODS:
                    if design == "reduced" and method == "quantile_conformal" and n == 50_000:
                        continue
                    yield name, method, n, "network", seed
        for learner in ("linear", "boosting"):
            for name in OTHER_CASES:
                for method in METHODS:
                    if design == "reduced" and method == "quantile_conformal":
                        continue
                    yield name, method, 10_000, learner, seed


def run(job):
    name, method, n, learner, target, seed = job
    torch.set_num_threads(1)
    model, statistic_name, grid = example(name)
    nuisance_grid = ec.NUISANCE_GRID if name == "nuisance" else None
    Quantile.target = TARGETS[target]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        warnings.simplefilter("ignore", fab.GridWarning)
        start = time.process_time()
        calibrator = ec.fit(
            model,
            model.statistic(statistic_name),
            n,
            seed,
            method=method,
            levels=ec.LEVELS,
            estimator=LEARNERS[learner](),
            nuisance_grid=nuisance_grid,
        )
        seconds = time.process_time() - start
        covered, weights = evaluate(name, calibrator)
        size = set_size(model, calibrator, grid, seed)
    return {
        **dict(zip(KEYS, job, strict=True)),
        "worst": covered.min(axis=0).round(5).tolist(),
        "worst_at": grid[covered.argmin(axis=0)].round(4).tolist(),
        "mean": (weights @ covered).round(5).tolist(),
        "error": (weights @ np.abs(covered - ec.LEVELS)).round(5).tolist(),
        "size": size.round(5).tolist(),
        "seconds": round(seconds, 2),
    }


def evaluate(name, calibrator):
    if name != "proportional":
        return ec.evaluate(name, calibrator)
    model, _, grid = example(name)
    covered = ec.law_coverage(model.law(grid), calibrator.critical_values(grid, ec.LEVELS))
    return covered, np.full(len(grid), 1 / len(grid))


def set_size(model, calibrator, grid, seed):
    # the share of the proposal that a set holds, the mean over fresh observations drawn
    # from the proposal, at each level; the observations are the same for every fit of a
    # seed
    rng = np.random.default_rng([seed, 202])
    x = model.simulate(model.prior.sample(OBSERVATIONS, rng=rng), rng=rng)
    theta, weights = grid, np.exp(model.prior.log_prob(grid))
    if calibrator.nuisance_grid is not None:
        theta = np.unique(grid[:, :1], axis=0)
        weights = np.ones(len(theta))
    mask = calibrator.confidence_sets(theta, x, ec.LEVELS).mask  # (observations, k, θ)
    return (mask @ (weights / weights.sum())).mean(axis=0)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=("full", "reduced"), default="full")
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--learners", nargs="+")
    parser.add_argument("--output", type=Path, default=HERE / "run.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="count the fits and stop")
    return parser.parse_args()


def main():
    args = arguments()
    done = set()
    if args.output.exists():
        lines = args.output.read_text(encoding="utf-8").splitlines()
        done = {tuple(json.loads(line)[key] for key in KEYS) for line in lines}
    filters = (args.names, args.methods, args.sizes, args.learners)
    todo = [
        (*job[:4], target, job[4])
        for job in jobs(args.design, args.seeds)
        if all(keep is None or value in keep for value, keep in zip(job, filters, strict=False))
        for target in TARGETS
    ]
    todo = [job for job in todo if job not in done]
    print(f"{len(todo)} fits to run, {len(done)} in {args.output}", flush=True)
    if args.dry_run:
        return
    start = time.time()
    with multiprocessing.Pool(args.processes) as pool, args.output.open("a") as file:
        for i, record in enumerate(pool.imap_unordered(run, todo), 1):
            file.write(json.dumps(record) + "\n")
            file.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"{i} of {len(todo)} fits, {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
