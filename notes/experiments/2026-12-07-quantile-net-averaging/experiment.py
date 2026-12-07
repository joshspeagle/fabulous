"""DECISIONS #69: NeuralQuantile with weight averaging, measured as Q-22 measured the
monotone network. The variants are fixed here before any run:

- "boosting": the package's default learner of "quantile";
- "reference": the package's NeuralQuantile;
- "ema_warmup": averaged.AveragedQuantile, decay 0.99 with warm-up;
- "fold_average" (added after the first run started, DECISIONS #73): averaged.FoldAveraged,
  the mean of five "ema_warmup" fits on four of five folds each; run by the mode
  "folds", which writes coverage_folds.jsonl with the same records as "coverage".

Two measurements:

- "spread": on fixed data (10,000 pairs, data seed 0), five fits of each network that
  differ only in its seed. At each θ of the coverage grid and each level, the coverage
  C(θ) = P(Λ_θ ≤ ĉ_α(θ)) from the exact law; its standard deviation over the five fits
  and the mean over the fits of C − (1 − α), each averaged over θ with prior weights
  (spread.jsonl);
- "coverage": the exact coverage by tests/exact_coverage.py on the four examples at
  2,000, 10,000 and 50,000 pairs and seeds 0 to 4: the worst deficit and the mean
  coverage minus the level, and the CPU seconds of the fit and evaluation (coverage.jsonl).

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> spread|coverage|folds
"""

import functools
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from averaged import AveragedQuantile, FoldAveraged

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile
from tests import exact_coverage as ec

HERE = Path(__file__).parent
VARIANTS = {"boosting": None, "reference": NeuralQuantile, "ema_warmup": AveragedQuantile}
VARIANTS["fold_average"] = FoldAveraged
NETWORKS = ("reference", "ema_warmup")
INITS = 5


def spread(job):
    name, variant = job
    model, statistic_name, grid = ec.example(name)

    def evaluate(theta, x):
        return model.evaluate(theta, x, statistic=statistic_name)

    statistic = fab.Statistic(evaluate)
    law = model.law(grid, statistic=statistic_name)
    covered = []
    for init in range(INITS):
        estimator = functools.partial(VARIANTS[variant], random_state=init)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)
            calibrator = ec.fit(model, statistic, 10_000, 0, levels=ec.LEVELS, estimator=estimator)
            covered.append(ec.law_coverage(law, calibrator.critical_values(grid, ec.LEVELS)))
    covered = np.array(covered)
    weights = np.exp(model.prior.log_prob(grid))
    weights /= weights.sum()
    return {
        "example": name,
        "variant": variant,
        "sd": (weights @ covered.std(axis=0, ddof=1)).tolist(),
        "bias": (weights @ (covered.mean(axis=0) - ec.LEVELS)).tolist(),
    }


def coverage(job):
    name, variant, n, seed = job
    start = time.process_time()
    covered, weights = ec.coverage(name, "quantile", n, seed, VARIANTS[variant])
    return {
        "example": name,
        "variant": variant,
        "n": n,
        "seed": seed,
        "worst": (ec.LEVELS - covered.min(axis=0)).tolist(),
        "mean": (weights @ covered - ec.LEVELS).tolist(),
        "seconds": time.process_time() - start,
    }


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "spread":
        jobs = [(name, v) for name in ("gaussian", "heteroscedastic") for v in NETWORKS]
        task, path = spread, HERE / "spread.jsonl"
    else:
        # the largest budget first, so that the slowest jobs do not finish last
        jobs = [
            (name, v, n, seed)
            for n in reversed(ec.SIZES)
            for name in ec.EXAMPLES
            for v in (["fold_average"] if mode == "folds" else ("boosting", *NETWORKS))
            for seed in ec.SEEDS
        ]
        name = "coverage_folds.jsonl" if mode == "folds" else "coverage.jsonl"
        task, path = coverage, HERE / name
    with Pool(4) as pool, path.open("w") as f:
        for record in pool.imap_unordered(task, jobs):
            f.write(json.dumps(record) + "\n")
            f.flush()
