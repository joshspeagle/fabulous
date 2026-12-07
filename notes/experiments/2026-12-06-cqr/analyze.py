"""The tables of analyze.out from run.jsonl: per level, the worst deficit and the mean
coverage minus the level, mean (seed sd) over five seeds; the fit-levels below the band
3√(α(1 − α)/n); and the mean CPU seconds per fit at 10,000 pairs.

Run from the repository root: python <this file> > <this directory>/analyze.out
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
VARIANTS = ("quantile", "partition", "conformal", "quantile_half", "cqr", "mondrian_cqr")
EXAMPLES = ("gaussian", "heteroscedastic", "heteroscedastic_2d", "counting")
LEVELS = np.array([0.68, 0.9, 0.95])

records = [json.loads(line) for line in (HERE / "run.jsonl").read_text().splitlines()]
for j, level in enumerate(LEVELS):
    for key, label in (("worst", "worst deficit"), ("mean", "mean coverage minus level")):
        print(f"\n## {label} at {level}: mean (seed sd) over five seeds")
        print("| example | n | " + " | ".join(VARIANTS) + " |")
        print("|---|---|" + "---|" * len(VARIANTS))
        for name in EXAMPLES:
            for n in (2000, 10000, 50000):
                cells = []
                for variant in VARIANTS:
                    values = np.array(
                        [
                            r[key][j]
                            for r in records
                            if (r["example"], r["n"], r["variant"]) == (name, n, variant)
                        ]
                    )
                    sign = "+" if key == "mean" else ""
                    cells.append(f"{values.mean():{sign}.3f} ({values.std(ddof=1):.3f})")
                print(f"| {name} | {n:,} | " + " | ".join(cells) + " |")
print(
    "\nfits below nominal mean coverage by more than 3*sqrt(a(1-a)/n), per variant, "
    "all sizes and levels:"
)
for variant in VARIANTS:
    below = [
        int((np.array(r["mean"]) < -3 * np.sqrt(LEVELS * (1 - LEVELS) / r["n"])).sum())
        for r in records
        if r["variant"] == variant
    ]
    print(f"  {variant}: {sum(below)} of {3 * len(below)}")
print("\nmean CPU seconds per fit at n=10,000:")
for variant in VARIANTS:
    seconds = [r["seconds"] for r in records if r["variant"] == variant and r["n"] == 10000]
    print(f"  {variant}: {np.mean(seconds):.2f}")
