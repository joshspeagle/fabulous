"""Issue #104: where the local error of "pvalue" on `heteroscedastic_2d` comes from. README.md
gives the parts. Appends one JSON line for each fit to diagnose.jsonl, with the exact
coverage of its 90% sets at each point of the grid, and skips the fits already there.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> [--parts pvalue quantile ...]
    [--output normal_scores.jsonl]
"""

import argparse
import json
import multiprocessing
import time
import warnings
from pathlib import Path

import numpy as np
import torch

import fabulous as fab
from fabulous.calibration import _pvalue
from fabulous.calibration._networks import NeuralMonotone
from tests import exact_coverage as ec

HERE = Path(__file__).parent
NAME, LEVEL = "heteroscedastic_2d", 0.9
FIRST = 100  # the first seed
# part: (pairs, fits)
PARTS = {
    "pvalue": (10_000, 20),
    "quantile": (10_000, 20),
    "learner": (10_000, 10),
    "long": (10_000, 20),
    "exact": (10_000, 5),
    "exact_long": (10_000, 5),
    "large": (300_000, 2),
}
# of the addition in README.md
LATER = {"pvalue_20k": (20_000, 10), "quantile_20k": (20_000, 10)}


class ExactLabels(NeuralMonotone):
    # fitted to G(τ ∣ θ) in place of the labels 1{t ≥ τ}
    def _data(self, x_name, X, y_name, y):
        features, _ = super()._data(x_name, X, y_name, y)
        model = ec.example(NAME)[0]
        law = [
            model.law(rows[:, 1:]).cdf(rows[:, 0])
            for rows in np.array_split(features, len(features) // 5_000 + 1)
        ]
        return features, 1 - np.concatenate(law)


def run(job):
    part, fit = job
    torch.set_num_threads(1)
    n = (PARTS | LATER)[part][0]
    seed = FIRST if part == "learner" else FIRST + fit
    NeuralMonotone.__init__.__kwdefaults__["epochs"] = 200 if part.endswith("long") else 40
    model, statistic, grid = ec.example(NAME)
    theta, x, rng = ec.simulate(model, n, seed)
    if part == "learner":
        rng = np.random.default_rng([seed, fit])
    start = time.process_time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        if part.startswith("exact"):
            t = model.statistic(statistic).paired(theta, x)
            method = _pvalue.PValue(np.array([]), None)
            _pvalue.NeuralMonotone = ExactLabels
            method.fit(theta, t, rng)
            _pvalue.NeuralMonotone = NeuralMonotone
            cutoffs = method.critical_values(grid, np.array([LEVEL]))
        else:
            method = "quantile" if part.startswith("quantile") else "pvalue"
            levels = [LEVEL] if method == "quantile" else None
            calibrator = fab.Calibrator(
                model.statistic(statistic), method=method, levels=levels, random_state=rng
            ).fit(theta, x)
            cutoffs = calibrator.critical_values(grid, [LEVEL])
            method = calibrator._method
    seconds = time.process_time() - start
    covered = ec.law_coverage(model.law(grid, statistic=statistic), cutoffs)[:, 0]
    return {
        "part": part,
        "fit": fit,
        "worst_deficit": round(LEVEL - covered.min(), 5),
        "worst_at": grid[covered.argmin()].round(3).tolist(),
        "epochs": getattr(getattr(method, "model", None), "epochs_", None),
        "seconds": round(seconds, 2),
        "coverage": covered.round(5).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", nargs="+", choices=PARTS | LATER, default=list(PARTS))
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--output", default="diagnose.jsonl", help="beside this file")
    args = parser.parse_args()
    path = HERE / args.output
    done = set()
    if path.exists():
        records = map(json.loads, path.read_text(encoding="utf-8").splitlines())
        done = {(record["part"], record["fit"]) for record in records}
    jobs = [(part, fit) for part in args.parts for fit in range((PARTS | LATER)[part][1])]
    with (
        multiprocessing.get_context("spawn").Pool(args.processes) as pool,
        path.open("a", encoding="utf-8") as output,
    ):
        for record in pool.imap_unordered(run, [job for job in jobs if job not in done]):
            print(json.dumps(record), file=output, flush=True)


if __name__ == "__main__":
    main()
