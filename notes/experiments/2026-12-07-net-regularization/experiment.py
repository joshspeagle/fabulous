"""Q-22 (DECISIONS #65): does regularization reduce the monotone network's fit-to-fit
variation? The variants and their settings are fixed here before any run.

- "coverage": exact coverage of each variant on the four examples at 2,000, 10,000 and
  50,000 pairs and five seeds, by the runner of notes/experiments/2026-12-06-smooth-
  pvalue/run.py, appended to coverage.jsonl.
- "spread": on fixed data (n = 10,000, data seed 0), five fits per variant that differ
  only in the network's seed. At each θ of the coverage grid and each exact u-quantile
  of the statistic's law (u = 0.025, ..., 0.975), the standard deviation of Ĝ over the
  five fits, and the mean of Ĝ − G, with G = 1 − u; their prior-weighted means over θ
  are appended to spread.jsonl.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> coverage|spread
"""

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-06-smooth-pvalue"))

import numpy as np
import regularized
import run

import fabulous as fab
from tests import exact_coverage as ec

HERE = Path(__file__).parent
VARIANTS = {
    "reference": {},
    "decay": {"weight_decay": 1e-2},
    "plateau": {"plateau": True},
    "ema": {"ema": 0.99},
    "combined": {"weight_decay": 1e-2, "plateau": True, "ema": 0.99},
    # round 2, fixed after round 1 showed "ema" behind "reference" at 2,000 pairs
    "ema_warmup": {"ema": 0.99, "ema_warmup": True},
}
U = np.arange(1, 40) / 40
INITS = 5


def estimator(options):
    return lambda random_state=None: regularized.RegularizedNet(
        **options, random_state=random_state
    )


def spread(job):
    name, variant = job
    model, statistic_name, grid = ec.example(name)
    statistic = fab.Statistic(lambda x, theta: model.evaluate(x, theta, statistic=statistic_name))
    tau = model.law(grid, statistic=statistic_name).ppf(U)
    fits = []
    for init in range(INITS):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)
            net = estimator(VARIANTS[variant])(random_state=init)
            calibrator = ec.fit(model, statistic, 10_000, 0, estimator=net)
        fits.append(calibrator._pvalues_at(tau.T, grid).T)
    fits = np.array(fits)
    weights = np.exp(model.prior.log_prob(grid))
    weights /= weights.sum()
    return {
        "example": name,
        "variant": variant,
        "sd": (weights @ fits.std(axis=0, ddof=1)).tolist(),
        "bias": (weights @ (fits.mean(axis=0) - (1 - U))).tolist(),
    }


if __name__ == "__main__":
    if sys.argv[1] == "coverage":
        sys.argv.pop(1)
        run.ESTIMATORS.update({v: estimator(o) for v, o in VARIANTS.items()})
        run.main(tuple(VARIANTS), HERE / "coverage.jsonl")
    else:
        out = HERE / "spread.jsonl"
        done = set()
        if out.exists():
            done = {
                tuple(json.loads(line)[k] for k in ("example", "variant"))
                for line in out.read_text().splitlines()
            }
        jobs = [
            (n, v) for n in ("gaussian", "heteroscedastic") for v in VARIANTS if (n, v) not in done
        ]
        with Pool(4) as pool, out.open("a") as f:
            for record in pool.imap_unordered(spread, jobs):
                f.write(json.dumps(record) + "\n")
                f.flush()
