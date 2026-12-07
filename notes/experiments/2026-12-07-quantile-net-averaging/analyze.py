"""Tables of the quantile network experiment from coverage.jsonl, coverage_folds.jsonl and
spread.jsonl: the mean worst deficit over five seeds of each variant, the paired
differences between variants with their standard errors, the CPU seconds, and the
fit-to-fit spread. Writes analyze.out.

Run from this directory: python analyze.py
"""

import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SEEDS = range(5)
PAIRS = [("ema_warmup", "reference"), ("fold_average", "ema_warmup")]


def load():
    runs = collections.defaultdict(dict)
    for name in ("coverage.jsonl", "coverage_folds.jsonl"):
        for line in (HERE / name).open():
            r = json.loads(line)
            runs[r["example"], r["n"], r["variant"]][r["seed"]] = r
    return runs


def worst(runs, key):
    return np.array([runs[key][s]["worst"] for s in SEEDS])


def main():
    runs = load()
    cells = sorted({(e, n) for e, n, _ in runs})
    variants = ("boosting", "reference", "ema_warmup", "fold_average")
    lines = ["Mean worst deficit over 5 seeds, levels 0.68 0.9 0.95; median CPU seconds"]
    for e, n in cells:
        for v in variants:
            w = worst(runs, (e, n, v)).mean(axis=0)
            seconds = np.median([runs[e, n, v][s]["seconds"] for s in SEEDS])
            lines.append(f"{e:18} {n:6} {v:13} {np.round(w, 3)} {seconds:7.1f}")
    for a, b in PAIRS:
        lines += ["", f"Paired difference of worst deficits, {a} − {b}: mean ± standard error"]
        for e, n in cells:
            d = worst(runs, (e, n, a)) - worst(runs, (e, n, b))
            se = d.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
            lines.append(f"{e:18} {n:6} {np.round(d.mean(axis=0), 3)} ± {np.round(se, 3)}")
    lines += ["", "Spread over 5 initializations on fixed data (sd, bias), prior-weighted"]
    for line in (HERE / "spread.jsonl").open():
        r = json.loads(line)
        lines.append(
            f"{r['example']:16} {r['variant']:11} sd {np.round(r['sd'], 4)} "
            f"bias {np.round(r['bias'], 4)}"
        )
    (HERE / "analyze.out").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
