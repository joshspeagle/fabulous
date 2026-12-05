"""Tables of e3: worst deficit and mean bias by example, method and n, mean (sd) over seeds."""

import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
groups = collections.defaultdict(list)
for line in open(HERE / "results.jsonl"):
    record = json.loads(line)
    groups[record["name"], record["method"], record["n"]].append(record)


def cells(values):
    pairs = zip(values.mean(0), values.std(0, ddof=1), strict=True)
    return "  ".join(f"{m:+.3f} ({s:.3f})" for m, s in pairs)


print("levels 0.68, 0.90, 0.95; mean (sd) over five seeds")
header = f"{'worst deficit':^46}  {'mean coverage minus nominal':^46}"
print(f"{'example':20}{'method':10}{'n':>7}  {header}")
for key in sorted(groups):
    records = groups[key]
    worst = np.array([r["worst"] for r in records])
    bias = np.array([r["mean"] for r in records])
    print(f"{key[0]:20}{key[1]:10}{key[2]:>7}  {cells(worst)}  {cells(bias)}")
