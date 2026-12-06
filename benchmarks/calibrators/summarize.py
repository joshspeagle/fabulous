"""Tables of a run of run.py: by example, candidate and n, mean (sd) over seeds.

python benchmarks/calibrators/summarize.py calibrators.jsonl
"""

import collections
import json
import sys

import numpy as np


def cells(values: np.ndarray) -> str:
    pairs = zip(values.mean(0), values.std(0, ddof=1), strict=True)
    return "  ".join(f"{m:+.3f} ({s:.3f})" for m, s in pairs)


groups = collections.defaultdict(list)
for line in open(sys.argv[1]):
    record = json.loads(line)
    if "setup" in record:
        print(json.dumps(record["setup"]))
    else:
        groups[record["example"], record["candidate"], record["n"]].append(record)

print("levels 0.68, 0.90, 0.95; mean (sd) over seeds; seconds: median per case")
header = f"{'worst deficit':^46}  {'mean coverage minus nominal':^46}"
print(f"{'example':20}{'candidate':19}{'n':>7}  {header}  seconds")
for key in sorted(groups):
    records = groups[key]
    worst = np.array([r["worst"] for r in records])
    bias = np.array([r["mean"] for r in records])
    seconds = np.median([r["seconds"] for r in records])
    print(f"{key[0]:20}{key[1]:19}{key[2]:>7}  {cells(worst)}  {cells(bias)}  {seconds:7.1f}")
