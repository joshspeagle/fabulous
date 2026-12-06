"""e1 round 1: which single change to the "pvalue" calibrator closes its local deficit?

Question: the "pvalue" calibrator covers less locally than "quantile" (e3: worst deficit
at 0.90, n = 10,000, of .100 against .061 on GaussianMean(1) and .149 against .076 on
Heteroscedastic(1)). Which of its parts carries the deficit: the cutoffs per pair and
their draw (cause 1), the classifier's capacity and regularization (cause 2), the
probability calibration of predict_proba (cause 3), or something else (cause 4)?

Design: GaussianMean(1) (Waldo) and Heteroscedastic(1), n = 10,000, seeds 0-4, the
calibration sets, grid and exact coverage of tests/exact_coverage.py; levels 0.68, 0.90,
0.95. Each variant changes one thing against the package's "pvalue" on the same
calibration sets; "quantile" and "pvalue" are re-run as baselines. Variants are listed in
common.VARIANTS. Fit cost is CPU seconds of one fit with one thread.

Falsification test (stated before the runs): "fix pvalue" survives if some change brings
the worst deficit of "pvalue" at 0.90 within one seed sd of "quantile"'s (mean over seeds
at most quantile's mean plus quantile's sd) on both models, with mean coverage within 3
binomial SE, 3√(α(1 − α)/n), of nominal, at a fit cost at most 5 times the baseline's.

Run: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> [variant ...]
Result (round1.out): the baselines reproduce e3 to the digit. The change that closes the
gap is early stopping on held-out whole pairs ("groupES"): worst deficit at 0.90 of .054
(.029) and .073 (.013) against "quantile"'s .061 (.013) and .076 (.013), mean coverage at
0.90 within 1.0 SE, at 0.82-0.87 of the baseline's cost. The default row-wise validation
split puts rows of every pair on both sides, the validation loss rewards fitting each
pair's statistic, and the fit runs 230-380 iterations instead of 100-210; more cutoffs
(K10, K20) make this worse (most fits hit the 500 cap), no early stopping is worst. Ĝ at
the exact cutoff is unbiased to 0.006 on average: the deficit is variance in θ, not the
probability calibration. Coarser bins (bins63) and more smoothing (leaf250, leaf1000,
leaves7) help partially, as regularizers of the same overfit.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

HERE = Path(__file__).parent
MODELS = ("gaussian", "heteroscedastic")


def task(case):
    record, covered = common.run(*case)
    return record


def table(records, variants, models=MODELS, seeds=5):
    alpha = 1 - common.LEVELS
    se = np.sqrt(alpha * (1 - alpha) / common.N)
    for name in models:
        base = [r["seconds"] for r in records if r["name"] == name and r["variant"] == "pvalue"]
        print(f"\n{name}, n = {common.N}, {seeds} seeds: mean (sd) over seeds; levels .68 .90 .95")
        print(
            f"{'variant':<13} {'worst deficit':<36} {'mean cov - nominal (z of seed mean)':<44}"
            f" {'cost':>5}  {'Ghat-a at c*: bias / sd':<34} rough@.90"
        )
        for v in variants:
            rs = [r for r in records if r["name"] == name and r["variant"] == v]
            if not rs:
                continue
            w = np.array([r["worst"] for r in rs])
            m = np.array([r["mean"] for r in rs])
            z = m.mean(axis=0) / se
            cost = np.mean([r["seconds"] for r in rs]) / np.mean(base)
            worst = " ".join(f"{a:.3f}({b:.3f})" for a, b in zip(w.mean(0), w.std(0, ddof=1)))
            mean = " ".join(f"{a:+.4f}({b:+.1f})" for a, b in zip(m.mean(0), z))
            g = ""
            if "g_bias" in rs[0]:
                gb = np.mean([r["g_bias"] for r in rs], axis=0)
                gs = np.mean([r["g_sd"] for r in rs], axis=0)
                g = " ".join(f"{a:+.3f}/{b:.3f}" for a, b in zip(gb, gs))
            rough = np.mean([r["rough"][1] for r in rs])
            print(f"{v:<13} {worst:<36} {mean:<44} {cost:5.2f}  {g:<34} {rough:.4f}")


if __name__ == "__main__":
    variants = sys.argv[1:] or list(common.VARIANTS)
    cases = [(name, v, seed) for v in variants for name in MODELS for seed in common.SEEDS]
    with Pool(4) as pool:
        records = pool.map(task, cases, chunksize=1)
    out = HERE / ("round1.jsonl" if not sys.argv[1:] else "extra.jsonl")
    with open(out, "a" if sys.argv[1:] else "w") as file:
        file.writelines(json.dumps(r) + "\n" for r in records)
    print(json.dumps({k: v for k, v in records[0].items()}))
    table(records, variants)
