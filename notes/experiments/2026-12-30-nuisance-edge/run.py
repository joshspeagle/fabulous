"""Worst coverage of 90% sets under a maximum over ν, by the range that ν is drawn from.

Run from the repository root, with PYTHONPATH=src:. and OMP_NUM_THREADS=1. A finished fit is
kept in run.jsonl and not repeated; `--table` prints the tables of the README from it.
"""

import argparse
import json
import pathlib
import warnings

import numpy as np

import fabulous as fab
from tests import exact_coverage as ec

LEVEL, PAIRS, SEEDS = 0.9, 20_000, 30
RANGES = ((0.6, 1.4), (0.52, 1.48), (0.4, 1.6))
METHODS = ("quantile", "pvalue")
RECORDS = pathlib.Path(__file__).with_name("run.jsonl")


def measure(method, low, high, seed):
    model, name, grid = ec.example("nuisance")
    rng = np.random.default_rng([seed, PAIRS])
    theta = rng.uniform([0, low], [model.theta_max, high], (PAIRS, 2))
    x = model.simulate(theta, rng=rng)
    calibrator = fab.Calibrator(
        model.statistic(name),
        method=method,
        levels=LEVEL,
        nuisance_grid=ec.NUISANCE_GRID,
        random_state=rng,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator.fit(theta, x)
    covered = ec.evaluate("nuisance", calibrator, np.array([LEVEL]))[0][:, 0]
    worst = grid[covered.argmin()]
    record = {"method": method, "low": low, "high": high, "seed": seed}
    return record | {
        "worst": float(covered.min()),
        "theta": float(worst[0]),
        "nu": round(float(worst[1]), 2),
        "mean": float(covered.mean()),
    }


def exact():
    # the worst coverage of the maximum of the exact critical values over the same ν
    model, name, grid = ec.example("nuisance")
    cutoffs = model.critical_value(
        grid[:, :1], LEVEL, nuisance_grid=ec.NUISANCE_GRID, statistic=name
    )
    return float(model.law(grid, statistic=name).cdf(cutoffs.ravel()).min())


def table(records):
    print(f"exact critical values: {exact():.3f}")
    values = {(r["method"], r["low"], r["seed"]): (r["worst"], r["mean"], r["nu"]) for r in records}
    for method in METHODS:
        first = None
        for low, high in RANGES:
            worst, mean, nu = np.array([values[method, low, seed] for seed in range(SEEDS)]).T
            first = worst if first is None else first
            gain = worst - first
            ends = np.isin(nu, [0.6, 1.4]).sum()
            print(
                f"{method:8} [{low}, {high}]: worst {worst.mean():.3f} "
                f"(sd {worst.std(ddof=1):.3f}, least {worst.min():.3f}), at an end of the grid "
                f"of ν in {ends}; gain {gain.mean():+.4f} "
                f"(se {gain.std(ddof=1) / np.sqrt(SEEDS):.4f}), {(gain > 0).sum()} of {SEEDS} "
                f"higher; mean coverage {mean.mean():.3f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=range(SEEDS))
    parser.add_argument("--table", action="store_true")
    arguments = parser.parse_args()
    lines = RECORDS.read_text().splitlines() if RECORDS.exists() else []
    records = [json.loads(line) for line in lines]
    if arguments.table:
        table(records)
        return
    done = {(r["method"], r["low"], r["seed"]) for r in records}
    for seed in arguments.seeds:
        for method in arguments.methods:
            for low, high in RANGES:
                if (method, low, seed) not in done:
                    line = json.dumps(measure(method, low, high, seed))
                    with RECORDS.open("a") as file:
                        file.write(line + "\n")


if __name__ == "__main__":
    main()
