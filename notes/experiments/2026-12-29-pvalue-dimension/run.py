"""Issue #104: the exact local coverage of "pvalue" with other neighborhoods of the cutoffs
and other widths of the θ layers, against "quantile". README.md gives the design. Appends one
JSON line for each fit to run.jsonl, and skips the fits already there.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> --variants present k200 ...
    [--names ...] [--sizes ...] [--seeds 10] [--limit SECONDS] [--output FILE]
"""

import argparse
import json
import multiprocessing
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import stats

import fabulous as fab
from fabulous.calibration import _pvalue
from fabulous.calibration._networks import NeuralMonotone
from tests import exact_coverage as ec

HERE = Path(__file__).parent
KEYS = ("name", "n", "seed", "variant")
# variant: (neighbors, units of each θ layer) with two calibration parameters
VARIANTS = {
    "quantile": (50, 64),
    "present": (50, 64),
    "k200": (200, 64),
    "k800": (800, 64),
    "w128": (50, 128),
    "w256": (50, 256),
    "k200_w128": (200, 128),  # "both" in README.md
}
SMOOTH_GRID = np.linspace(-1, 1, 9)[:, None]  # of ν


def sigma(nu):
    return 1 + 0.5 * np.cos(np.pi * (nu - 0.3))


def smooth_nuisance(n, seed, **options):
    # the model of docs/how-to/handle-nuisances.md; the coverage on 41 values of θ by 41 of ν
    rng = np.random.default_rng([seed, n])
    parameters = np.column_stack([rng.uniform(-5, 5, n), rng.uniform(-1, 1, n)])
    x = parameters[:, :1] + sigma(parameters[:, 1:]) * rng.standard_normal((n, 1))
    statistic = fab.Statistic(lambda theta, x: ((x - theta[:, :1]) ** 2)[:, 0])
    start = time.process_time()
    calibrator = fab.Calibrator(
        statistic, nuisance_grid=SMOOTH_GRID, random_state=rng, **options
    ).fit(parameters, x)
    seconds = time.process_time() - start
    theta, nu = np.linspace(-5, 5, 41), np.linspace(-1, 1, 41)
    cutoffs = calibrator.critical_values(theta[:, None], ec.LEVELS)
    covered = stats.chi2(1).cdf(cutoffs[:, None] / sigma(nu)[None, :, None] ** 2)
    grid = np.stack(np.meshgrid(theta, nu, indexing="ij"), axis=-1).reshape(-1, 2)
    return covered.reshape(-1, 3), np.full(len(grid), 1 / len(grid)), grid, seconds


def run(job):
    name, n, seed, variant = job
    torch.set_num_threads(1)
    neighbors, width = VARIANTS[variant]
    _pvalue._NEIGHBORS = neighbors
    NeuralMonotone.__init__.__kwdefaults__["hidden"] = (width, width)
    method = "quantile" if variant == "quantile" else "pvalue"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        if name == "smooth_nuisance":
            levels = ec.LEVELS if method == "quantile" else None
            covered, weights, grid, seconds = smooth_nuisance(n, seed, method=method, levels=levels)
        else:
            start = time.process_time()
            calibrator = ec.calibrate(name, method, n, seed)
            seconds = time.process_time() - start
            covered, weights = ec.evaluate(name, calibrator)
            grid = ec.example(name)[2]
    return {
        **dict(zip(KEYS, job, strict=True)),
        "deficit": (ec.LEVELS - covered.min(axis=0)).round(5).tolist(),
        "worst_at": grid[covered.argmin(axis=0)].round(3).tolist(),
        "mean": (weights @ covered).round(5).tolist(),
        "error": (weights @ np.abs(covered - ec.LEVELS)).round(5).tolist(),
        "seconds": round(seconds, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, required=True)
    parser.add_argument("--names", nargs="+", default=["heteroscedastic_2d"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[10_000])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--limit", type=float, default=500, help="start no fit after this")
    parser.add_argument("--output", default="run.jsonl", help="beside this file")
    args = parser.parse_args()
    path = HERE / args.output
    done = set()
    if path.exists():
        records = map(json.loads, path.read_text(encoding="utf-8").splitlines())
        done = {tuple(record[key] for key in KEYS) for record in records}
    jobs = [
        (name, n, seed, variant)
        for seed in range(args.seeds)
        for name in args.names
        for n in args.sizes
        for variant in args.variants
    ]
    todo = [job for job in jobs if job not in done]
    start = time.monotonic()
    with (
        multiprocessing.get_context("spawn").Pool(2) as pool,
        path.open("a", encoding="utf-8") as output,
    ):
        running = []
        while (todo and time.monotonic() - start < args.limit) or running:
            while todo and len(running) < 2 and time.monotonic() - start < args.limit:
                running.append(pool.apply_async(run, (todo.pop(0),)))
            for result in [result for result in running if result.ready()]:
                print(json.dumps(result.get()), file=output, flush=True)
                running.remove(result)
            time.sleep(0.05)
    print(f"{len(todo)} fits left")


if __name__ == "__main__":
    main()
