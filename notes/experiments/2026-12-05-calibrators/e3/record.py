"""e3: the exact local coverage of fabulous's calibrators (milestone 3.5, issue #19).

Question: does the implementation of `fab.Calibrator` reproduce the benchmarks of e1 and
e2 where the models coincide, and what are its deficits on the examples that the slow
tests of `tests/test_calibration_coverage.py` use?

Design: the computation of the slow tests (`tests/exact_coverage.py`), imported, so the
record is the tests' own:
four examples (`GaussianMean(1)` with the exact Waldo statistic, `Heteroscedastic(1)`,
which is e1's M2, `Heteroscedastic(2)`, on [−5, 5]² unlike e1's M3, and `Counting`,
e1's M4), the default learners of `"quantile"` and `"pvalue"`, n = 2,000, 10,000 and
50,000, five seeds, levels 0.68, 0.90 and 0.95. Run from the repository root:
`OMP_NUM_THREADS=1 PYTHONPATH=. python notes/experiments/2026-12-05-calibrators/e3/record.py`.

Result: see summary.out and the README.
"""

import json
from multiprocessing import Pool
from pathlib import Path

from tests import exact_coverage as cases

HERE = Path(__file__).parent


def run(case):
    name, method, n, seed = case
    covered, weights = cases.coverage(name, method, n, seed)
    return {
        "name": name,
        "method": method,
        "n": n,
        "seed": seed,
        "worst": (cases.LEVELS - covered.min(axis=0)).tolist(),
        "mean": (weights @ covered - cases.LEVELS).tolist(),
    }


if __name__ == "__main__":
    examples = ("gaussian", "heteroscedastic", "heteroscedastic_2d", "counting")
    cases_ = [(name, method) for name in examples for method in ("quantile", "pvalue")]
    grid = [(*case, n, seed) for case in cases_ for n in cases.SIZES for seed in cases.SEEDS]
    with Pool(4) as pool:
        records = pool.map(run, grid)
    with open(HERE / "results.jsonl", "w") as file:
        file.writelines(json.dumps(record) + "\n" for record in records)
