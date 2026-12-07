"""Compare calibration learners by their exact local coverage (spec §7.6).

Each candidate is fitted on the calibration sets of the slow coverage tests
(`tests/exact_coverage.py`): four examples whose statistic has a closed-form
law, five seeds per calibration size, levels 0.68, 0.90 and 0.95. Its coverage at each
point of an evaluation grid is then exact, so the worst deficit over the grid and the
mean coverage over the proposal carry only the calibration set's randomness. A case's
seconds are the wall-clock time of the whole case: simulation, the statistic, the fit,
prediction and the exact evaluation, of which the fit is most for the learned methods.

Run from the repository root, with one thread per fit:

    OMP_NUM_THREADS=1 PYTHONPATH=. python benchmarks/calibrators/run.py --sizes 10000 --workers 3

It writes one JSON line per (example, candidate, n, seed) to a new output file, after a
first line that records the commit, machine, thread setting and library versions.
"""

import argparse
import functools
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

from fabulous.calibration import backends
from tests import exact_coverage as cases

# CatBoost ignores OMP_NUM_THREADS, so its thread count is set; a "pvalue" estimator is
# an instance, built in the worker from the number of parameters so that only the
# selected candidates need their extras; None is the method's default learner
CANDIDATES = {
    "hgb_quantile": ("quantile", backends.boosting_quantile),
    "hgb_pvalue": ("pvalue", backends.boosting_monotone),
    "quantile_conformal": ("quantile_conformal", None),
    "partition": ("partition", None),
    "catboost_quantile": (
        "quantile",
        functools.partial(backends.catboost_quantile, thread_count=1),
    ),
    "catboost_pvalue": ("pvalue", lambda dim: backends.catboost_monotone(thread_count=1)),
    "neural_quantile": ("quantile", None),
    "neural_pvalue": ("pvalue", None),
}
PACKAGES = ("numpy", "scipy", "scikit-learn", "catboost", "torch", "fabulous-sbi")


def processor() -> str:
    # the CPU model on Linux, where platform.processor() gives only the architecture
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def setup() -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "commit": commit,
        "python": platform.python_version(),
        "machine": f"{processor()}, {os.cpu_count()} logical CPUs",
        "threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "versions": {name: version(name) for name in PACKAGES},
    }


def version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def run(case: tuple[str, str, int, int]) -> dict[str, object]:
    name, candidate, n, seed = case
    method, estimator = CANDIDATES[candidate]
    if method == "pvalue" and estimator is not None:
        estimator = estimator(cases.example(name)[2].shape[1])
    start = time.perf_counter()
    # uncached: each case is run once, and a CatBoost estimator is not hashable
    covered, weights = cases.coverage.__wrapped__(name, method, n, seed, estimator)
    seconds = time.perf_counter() - start
    return {
        "example": name,
        "candidate": candidate,
        "n": n,
        "seed": seed,
        "worst": (cases.LEVELS - covered.min(axis=0)).tolist(),
        "mean": (weights @ covered - cases.LEVELS).tolist(),
        "seconds": seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    parser.add_argument("--examples", nargs="+", default=list(cases.EXAMPLES))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(cases.SIZES))
    parser.add_argument("--seeds", type=int, default=len(cases.SEEDS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("calibrators.jsonl"))
    arguments = parser.parse_args()
    grid = [
        (name, candidate, n, seed)
        for name in arguments.examples
        for candidate in arguments.candidates
        for n in arguments.sizes
        for seed in range(arguments.seeds)
    ]
    # a new file per run, so that runs from different setups are never pooled
    with open(arguments.output, "x") as file:
        file.write(json.dumps({"setup": setup()}) + "\n")
        with Pool(arguments.workers) as pool:
            for record in pool.imap_unordered(run, grid):
                file.write(json.dumps(record) + "\n")
                file.flush()


if __name__ == "__main__":
    main()
