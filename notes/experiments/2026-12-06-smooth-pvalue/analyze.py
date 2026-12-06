"""Summarize run.jsonl and monotone.jsonl: per example, n and variant, the mean (sd) over
seeds of the worst deficit and of the mean coverage error at 0.68 / 0.90 / 0.95, the
disconnected share at the three levels, and the CPU time relative to the default
"pvalue" fit of the same example, n and seed.

Run from the repository root: python <this file> > <this folder>/analyze.out
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
records = [
    json.loads(line)
    for name in ("run.jsonl", "monotone.jsonl")
    for line in (HERE / name).read_text().splitlines()
]
groups = defaultdict(list)
for r in records:
    groups[r["example"], r["n"], r["variant"]].append(r)
seconds = {
    (r["example"], r["n"], r["seed"]): r["seconds"] for r in records if r["variant"] == "default"
}


def cell(values):
    values = np.array(values)
    return " / ".join(
        f"{m:.3f} ({s:.3f})" for m, s in zip(values.mean(0), values.std(0, ddof=1), strict=True)
    )


print("example n variant | worst deficit | mean coverage − level | disconnected | time / default")
for (name, n, variant), rows in sorted(groups.items()):
    worst = cell([r["worst"] for r in rows])
    mean = " / ".join(f"{m:+.4f}" for m in np.mean([r["mean"] for r in rows], axis=0))
    cut = rows[0]["disconnected"]
    disconnected = (
        "-"
        if cut is None
        else " / ".join(f"{m:.2f}" for m in np.mean([r["disconnected"] for r in rows], axis=0))
    )
    ratio = np.median([r["seconds"] / seconds[name, n, r["seed"]] for r in rows])
    count = f"{len(rows)} seeds"
    print(f"{name} {n} {variant} | {worst} | {mean} | {disconnected} | {ratio:.2f} ({count})")
