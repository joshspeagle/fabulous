"""A smooth default for "pvalue" (issue #117): the default boosting learner, as fixed by
#120 and #124, against scikit-learn's MLPClassifier and against "quantile".

The MLP is e2's (notes/experiments/2026-12-06-pvalue-deficit/e2/common.py), fixed there
before any run and not tuned here: standardized (τ, θ), two ReLU layers of 64, Adam at
10⁻³, batches of 512, 20 epochs, no early stopping. It is passed to the public API as
`estimator=`, so its sets come from `critical_values` and `pvalues` as a user's would.
The four exact examples, n = 2,000, 10,000 and 50,000, seeds 0 to 4, with the seeding of
tests/exact_coverage.py, so "quantile" and the default at 10,000 reproduce its RECORDED.

Per fit: the worst deficit max_θ (level − C(θ)) and the proposal-weighted mean coverage
minus the level, at 0.68 / 0.90 / 0.95; the share of 300 fixed test observations whose
1-D set on the 200-point grid has more than one run of accepted points (the exact sets
are connected; not computed in 2-D); the fit's CPU seconds, one thread; and whether the
package refused critical values because Ĝ rose in τ, in which case the coverage is
computed from the p-values by quadrature over the law's quantiles.

Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fabulous as fab
from tests import exact_coverage as ec

HERE = Path(__file__).parent
TESTS = 300
QUANTILES = (np.arange(1000) + 0.5) / 1000


def mlp():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 64),
            batch_size=512,
            max_iter=20,
            early_stopping=False,
            tol=0,
            n_iter_no_change=10**9,
            learning_rate_init=1e-3,
        ),
    )


def runs(accepted):
    padded = np.pad(accepted, ((0, 0), (1, 0)))
    return (np.diff(padded.astype(int), axis=1) == 1).sum(axis=1)


def one(job):
    name, variant, n, seed = job
    model, statistic_name, grid = ec.example(name)
    statistic = fab.Statistic(
        lambda x, theta: model.evaluate(x, theta, statistic=statistic_name),
        discrete=name == "counting",
    )
    method = "quantile" if variant == "quantile" else "pvalue"
    options = {"levels": ec.LEVELS} if method == "quantile" else {}
    if variant in ESTIMATORS:
        options["estimator"] = ESTIMATORS[variant]()
    refused = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", fab.CalibrationWarning)
        start = time.process_time()
        calibrator = ec.fit(model, statistic, n, seed, method=method, **options)
        seconds = time.process_time() - start
        law = model.law(grid, statistic=statistic_name)
        if method == "pvalue" and name == "counting":
            pvalues = calibrator._pvalues_at(law.support.T, grid).T
            accepted = pvalues[:, None, :] > 1 - ec.LEVELS[:, None]
            covered = (law.pmf[:, None] * accepted).sum(axis=2)
        else:
            try:
                covered = ec.law_coverage(law, calibrator.critical_values(grid, ec.LEVELS))
            except ValueError:
                # refused: Ĝ rises in τ at some θ, so coverage is P(p̂(Λ; θ) > α), by
                # the midpoint quadrature of e1 and e2 over 1,000 quantiles of the law
                refused = True
                values = law.ppf(QUANTILES)
                pvalues = calibrator._pvalues_at(values.T, grid).T
                covered = (pvalues[:, None, :] > 1 - ec.LEVELS[:, None]).mean(axis=2)
        disconnected = None
        if grid.shape[1] == 1:
            rng = np.random.default_rng(12345)
            x = model.simulate(model.prior.sample(TESTS, rng=rng), rng=rng)
            if method == "quantile":
                values = statistic.grid(x, grid)
                cutoffs = calibrator.critical_values(grid, ec.LEVELS)
                accepted = [values <= cutoffs[:, j] for j in range(len(ec.LEVELS))]
            else:
                p = calibrator.pvalues(x, grid).values
                accepted = [p > 1 - level for level in ec.LEVELS]
            disconnected = [float((runs(a) > 1).mean()) for a in accepted]
    weights = np.exp(model.prior.log_prob(grid))
    weights /= weights.sum()
    return {
        "example": name,
        "variant": variant,
        "n": n,
        "seed": seed,
        "worst": (ec.LEVELS - covered).max(axis=0).tolist(),
        "mean": (weights @ covered - ec.LEVELS).tolist(),
        "disconnected": disconnected,
        "seconds": seconds,
        "refused": refused,
        # each message to its last whole word within 80 characters
        "warnings": sorted({str(w.message)[:80].rsplit(" ", 1)[0] for w in caught}),
    }


def main(variants, out):
    # appends the records of the jobs not yet in out
    jobs = [
        (name, variant, n, seed)
        for n in ec.SIZES
        for name in ec.EXAMPLES
        for variant in variants
        for seed in ec.SEEDS
    ]
    done = set()
    if out.exists():
        done = {
            tuple(json.loads(line)[k] for k in ("example", "variant", "n", "seed"))
            for line in out.read_text().splitlines()
        }
    jobs = [j for j in jobs if j not in done]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool, out.open("a") as f:
        for record in pool.imap_unordered(one, jobs):
            f.write(json.dumps(record) + "\n")
            f.flush()


ESTIMATORS = {"mlp": mlp}

if __name__ == "__main__":
    main(("quantile", "default", "mlp"), HERE / "run.jsonl")
