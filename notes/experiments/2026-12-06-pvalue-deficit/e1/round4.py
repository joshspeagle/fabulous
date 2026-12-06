"""e1 round 4: do the smooth learners' gains hold on 20 seeds and on Heteroscedastic(2)?

Question: round 3 found that "mlp" and "monotone_net" (smooth.py) cut the worst local
deficit of "pvalue" below that of "quantile" and give connected sets. Part C repeats the
1D comparison on seeds 5-19 (fixed in advance), so that with round 3 each method has 20
seeds; part B fits Heteroscedastic(2) on [-5, 5]^2 (30 x 30 grid), seeds 0-4, where the
coverage of p-value variants is computed from the 1,000 midpoint quantiles of the exact
law (`law.ppf`, the model's quadrature and Newton solver). The share of disconnected
sets is not computed in 2D (its runs count is a 1D notion; the column is meaningless
there and reported as computed along the flattened grid only for completeness).

Run: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
Result (round4.out): on 20 seeds the 1D gains hold (worst at 0.90: mlp .029 and .017,
monotone_net .020 and .038, quantile .064 and .079). On Heteroscedastic(2): mlp .051
(.029), monotone_net .102 (.026), groupES .105 (.030), quantile .126 (.014), pvalue .285
(.074). Neither smooth learner's Ĝ rose in τ by more than 0.01 anywhere.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import round3  # noqa: E402

HERE = Path(__file__).parent
ONE_D = ("gaussian", "heteroscedastic")
METHODS = ("quantile", "pvalue", "groupES", "mlp", "monotone_net")

if __name__ == "__main__":
    part_c = [(m, v, s) for v in METHODS for m in ONE_D for s in range(5, 20)]
    part_b = [("heteroscedastic_2d", v, s) for v in METHODS for s in range(5)]
    with Pool(4) as pool:
        records = pool.map(round3.run, part_b + part_c, chunksize=1)
    with open(HERE / "round4.jsonl", "w") as file:
        file.writelines(json.dumps(r) + "\n" for r in records)
    first = [json.loads(line) for line in open(HERE / "round3.jsonl")]
    print("=== part B: Heteroscedastic(2), 5 seeds ===")
    round3.MODELS = ("heteroscedastic_2d",)
    round3.table([r for r in records if r["name"] == "heteroscedastic_2d"], METHODS)
    print("\n=== part C: 1D, seeds 0-19 (round 3 plus this run) ===")
    round3.MODELS = ONE_D
    round3.table(first + [r for r in records if r["name"] != "heteroscedastic_2d"], METHODS)
    print("\nshare of grid θ where Ĝ rises by > 0.01 in τ (this run's seeds only):")
    for v in METHODS:
        for m in (*ONE_D, "heteroscedastic_2d"):
            rs = [r["nonmonotone"] for r in records if r["name"] == m and r["variant"] == v]
            print(f"  {v:<14}{m:<20}{sum(rs) / len(rs):.3f}")
