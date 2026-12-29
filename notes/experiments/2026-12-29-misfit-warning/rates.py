"""How often `fit` warns that the calibration pairs contradict the learned cutoffs.

`python rates.py CASE METHOD N FIRST LAST` fits one calibrator at level 0.9 for each
seed, on an example of tests/exact_coverage.py or on "tutorial", the regressor tutorial, and
appends one line to rates.jsonl: the seeds that warned, each with the range of θ, the share
of its neighboring pairs above the cutoff, and the mean exact coverage over that range where
the law is known.
`python rates.py` prints the table of rates.jsonl. Run from the repository's root with it on
PYTHONPATH.
"""

import collections
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import fabulous as fab
from tests.exact_coverage import NUISANCE_GRID, example, simulate

LEVEL = 0.9
RESULTS = Path(__file__).with_name("rates.jsonl")
TIMES = np.linspace(0, 4, 20)


def decay(theta, rng):
    return np.exp(-theta * TIMES) + rng.normal(0, 0.05, (len(theta), 20))


def tutorial(n, seed):
    rng = np.random.default_rng([seed, n])
    trained = rng.uniform(0.1, 3, (20_000, 1))
    regressor = HistGradientBoostingRegressor(random_state=int(rng.integers(2**31)))
    regressor.fit(decay(trained, rng), trained[:, 0])
    theta = rng.uniform(0.1, 3, (n, 1))
    return fab.Waldo.from_moments(regressor.predict), theta, decay(theta, rng), rng


def fit(case, method, n, seed):
    # the calibrator, the exact law of its statistic where it is known, and its pairs
    law = None
    if case == "tutorial":
        statistic, theta, x, rng = tutorial(n, seed)
    else:
        model, name, _ = example(case)
        statistic = model.statistic(name)
        theta, x, rng = simulate(model, n, seed)
        if case not in ("counting", "nuisance"):  # their sets are not {λ ≤ c} at a law's c

            def law(theta):
                return model.law(theta, statistic=name)

    calibrator = fab.Calibrator(
        statistic,
        method=method,
        levels=None if method == "pvalue" else LEVEL,
        nuisance_grid=NUISANCE_GRID if case == "nuisance" else None,
        random_state=rng,
    )
    return calibrator.fit(theta, x), law, theta, x


def covered(calibrator, law, bounds):
    # the exact coverage averaged over 20 midpoints of the range of each parameter
    axes = [low + (high - low) * (np.arange(20) + 0.5) / 20 for low, high in bounds]
    theta = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, len(axes))
    return float(law(theta).cdf(calibrator.critical_values(theta, LEVEL)).mean())


def run(case, method, n, first, last):
    warned, start = {}, time.perf_counter()
    for seed in range(first, last):
        calibrator, law, *_ = fit(case, method, n, seed)
        misfit = calibrator._misfit
        if misfit.excess.any():
            share = misfit.counts[misfit.worst] / misfit.neighbors[misfit.worst[0]]
            coverage = None if law is None else round(covered(calibrator, law, misfit.bounds), 3)
            warned[seed] = [misfit.bounds.round(4).tolist(), round(float(share), 3), coverage]
    line = {
        "case": case,
        "method": method,
        "n": n,
        "seeds": [first, last],
        "warned": warned,
        "seconds": round(time.perf_counter() - start),
    }
    with RESULTS.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def table():
    fits, warned = collections.Counter(), collections.defaultdict(list)
    for text in RESULTS.read_text(encoding="utf-8").splitlines():
        line = json.loads(text)
        key = tuple(str(line[name]) for name in ("case", "method", "n"))
        fits[key] += line["seeds"][1] - line["seeds"][0]
        warned[key] += line["warned"].values()
    print("| Case | Method | Pairs | Fits | Warned | Coverage where it warned |")
    print("|---|---|---|---|---|---|")
    for key, count in fits.items():
        known = [entry[2] for entry in warned[key] if entry[2] is not None]
        coverage = f"{min(known):.2f} to {max(known):.2f}" if known else ""
        print(f"| {' | '.join(key)} | {count} | {len(warned[key])} | {coverage} |")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        table()
    else:
        case, method, *numbers = sys.argv[1:]
        warnings.simplefilter("ignore", fab.FabulousWarning)
        run(case, method, *map(int, numbers))
