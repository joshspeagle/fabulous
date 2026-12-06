"""e1 round 2: does holding out whole pairs for early stopping fix "pvalue", and is it robust?

Question: round 1 found that the default learner's early stopping, which validates on a
random 10% of the augmented rows, lets every pair's rows into training and validation at
once, so the validation loss rewards fitting each pair's statistic and stops late
(230-380 iterations against 100-210 when whole pairs are held out), and that holding out
whole pairs ("groupES") closes the gap to "quantile". This round asks (A) whether, under
that early stopping, more cutoffs or stratified cutoffs (cause 1) or coarser bins help
further; (B) whether the fix carries to Heteroscedastic(2) on [-5, 5]^2 (30 x 30 grid);
(C) whether the 1D comparison holds on 15 further seeds (5-19).

Design: as round 1 (common.py). Same seeds rule; seeds 5-19 are fixed in advance.
Run: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
Result (round2.out): under groupES, more cutoffs, stratified cutoffs or coarser bins
change the worst deficit by less than a seed sd; groupES carries to Heteroscedastic(2)
(.105 (.030) against quantile's .126 (.014) and pvalue's .285 (.074)), and holds on 20
seeds (.061 vs .064 and .075 vs .079). It leaves a conservative bias at 0.95 on the
heteroscedastic models (+0.010 to +0.014, z +4 to +6), and at 0.90 in 2D (+0.012).
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import round1  # noqa: E402

HERE = Path(__file__).parent
ONE_D = ("gaussian", "heteroscedastic")
PARTS = {
    "A": (ONE_D, ("pvalue", "groupES", "groupES_K10", "groupES_K20", "groupES_strata",
                  "groupES_bins63"), range(5)),
    "B": (("heteroscedastic_2d",), ("quantile", "pvalue", "groupES", "bins63",
                                    "groupES_bins63"), range(5)),
    "C": (ONE_D, ("quantile", "pvalue", "groupES", "bins63", "groupES_bins63"), range(20)),
}


if __name__ == "__main__":
    first = [json.loads(line) for line in open(HERE / "round1.jsonl")]
    done = {(r["name"], r["variant"], r["seed"]) for r in first}
    cases = sorted(
        {(m, v, s) for models, variants, seeds in PARTS.values()
         for m in models for v in variants for s in seeds} - done
    )
    with Pool(4) as pool:
        new = pool.map(round1.task, cases, chunksize=1)
    with open(HERE / "round2.jsonl", "w") as file:
        file.writelines(json.dumps(r) + "\n" for r in new)
    records = first + new
    for part, (models, variants, seeds) in PARTS.items():
        print(f"\n=== part {part} ===")
        chosen = [r for r in records if r["seed"] in seeds]
        round1.table(chosen, variants, models, len(seeds))
