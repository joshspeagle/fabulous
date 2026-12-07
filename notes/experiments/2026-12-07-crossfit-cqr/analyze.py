"""The tables of analyze.out, from run.jsonl and the "quantile", "quantile_half" and "cqr"
records of ../2026-12-06-cqr/run.jsonl, which share each seed's pairs:

- the worst deficit at 0.90, mean (seed sd) over five seeds;
- the paired differences from "quantile", mean (standard error) over the seeds, on the
  continuous examples, at each level;
- the fit-levels whose mean coverage is below the band 3√(α(1 − α)/n), counted without
  "heteroscedastic_2d", whose mean coverage the grid measures with an error
  (../2026-12-06-cqr/README.md);
- the mean CPU seconds per fit at 10,000 pairs;
- round 2's controls, "quantile_bag" (run.jsonl) and "quantile_matched" (control.jsonl,
  continuous examples only).

Run from the repository root: python <this file> > <this directory>/analyze.out
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OLD = ("quantile", "quantile_half", "cqr")
VARIANTS = (*OLD, "cqr_swap", "cqr_cv", "cqr_full", "quantile_bag", "quantile_matched")
EXAMPLES = ("gaussian", "heteroscedastic", "heteroscedastic_2d", "counting")
CONTINUOUS = EXAMPLES[:3]
SIZES = (2000, 10000, 50000)
LEVELS = np.array([0.68, 0.9, 0.95])


def read(path, keep):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if r["variant"] in keep]


records = (
    read(HERE.parent / "2026-12-06-cqr" / "run.jsonl", OLD)
    + read(HERE / "run.jsonl", VARIANTS)
    + read(HERE / "control.jsonl", VARIANTS)
)


def values(key, name, n, variant, j):
    # one value per seed, in seed order
    rows = sorted(
        (r for r in records if (r["example"], r["n"], r["variant"]) == (name, n, variant)),
        key=lambda r: r["seed"],
    )
    return np.array([r[key][j] for r in rows])


print("## worst deficit at 0.9: mean (seed sd) over five seeds")
print("| example | n | " + " | ".join(VARIANTS) + " |")
print("|---|---|" + "---|" * len(VARIANTS))
for name in EXAMPLES:
    for n in SIZES:
        cells = [values("worst", name, n, v, 1) for v in VARIANTS]
        cells = [f"{c.mean():.3f} ({c.std(ddof=1):.3f})" if len(c) else "-" for c in cells]
        print(f"| {name} | {n:,} | " + " | ".join(cells) + " |")
for j, level in enumerate(LEVELS):
    print(f"\n## worst deficit minus that of quantile at {level}: mean (se), paired by seed")
    print("| example | n | " + " | ".join(VARIANTS[1:]) + " |")
    print("|---|---|" + "---|" * (len(VARIANTS) - 1))
    for name in CONTINUOUS:
        for n in SIZES:
            base = values("worst", name, n, "quantile", j)
            cells = []
            for variant in VARIANTS[1:]:
                d = values("worst", name, n, variant, j) - base
                cells.append(f"{d.mean():+.3f} ({d.std(ddof=1) / np.sqrt(len(d)):.3f})")
            print(f"| {name} | {n:,} | " + " | ".join(cells) + " |")
print("\n## fit-levels below the band, without heteroscedastic_2d")
for variant in VARIANTS:
    below = [
        int((np.array(r["mean"]) < -3 * np.sqrt(LEVELS * (1 - LEVELS) / r["n"])).sum())
        for r in records
        if r["variant"] == variant and r["example"] != "heteroscedastic_2d"
    ]
    print(f"  {variant}: {sum(below)} of {3 * len(below)}")
print("\n## mean coverage minus level at 0.9 on the gaussian: mean (seed sd)")
for variant in VARIANTS:
    cells = [values("mean", "gaussian", n, variant, 1) for n in SIZES]
    print(f"  {variant}: " + ", ".join(f"{c.mean():+.4f} ({c.std(ddof=1):.4f})" for c in cells))
print("\n## mean CPU seconds per fit at 10,000 pairs")
for variant in VARIANTS:
    seconds = [
        r["seconds"]
        for r in records
        if r["variant"] == variant and r["n"] == 10000 and "seconds" in r
    ]
    if seconds:
        print(f"  {variant}: {np.mean(seconds):.2f}")
