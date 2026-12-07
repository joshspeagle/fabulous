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
    lines += ["", "Mean worst deficit as a share of boosting's, cell by cell, then averaged"]
    for v in variants[1:]:
        ratios = {
            (e, n): worst(runs, (e, n, v)).mean(axis=0)
            / worst(runs, (e, n, "boosting")).mean(axis=0)
            for e, n in cells
        }
        by_example = {
            e: np.mean([r for (x, _), r in ratios.items() if x == e])
            for e in sorted({e for e, _ in cells})
        }
        above = [(c, j) for c, r in ratios.items() for j in range(3) if r[j] > 1]
        lines.append(
            f"{v:13} all {np.mean(list(ratios.values())):.3f} "
            + " ".join(f"{e} {r:.3f}" for e, r in by_example.items())
            + f"; above 1 in {above}"
        )
    for a, b in PAIRS:
        lines += ["", f"Paired difference of worst deficits, {a} − {b}: mean ± standard error"]
        means, errors = [], []
        for e, n in cells:
            d = worst(runs, (e, n, a)) - worst(runs, (e, n, b))
            se = d.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
            means.append(d.mean(axis=0))
            errors.append(se)
            lines.append(f"{e:18} {n:6} {np.round(d.mean(axis=0), 4)} ± {np.round(se, 4)}")
        means, errors = np.array(means), np.array(errors)
        z = np.divide(means, errors, out=np.zeros_like(means), where=errors > 0)
        spread = np.array([worst(runs, (e, n, b)).std(axis=0, ddof=1) for e, n in cells])
        lines.append(
            f"|mean| below the seed standard deviation of {b} in "
            f"{(np.abs(means) < spread).sum()} of {means.size}"
        )
        lines.append(
            f"lower {(means < 0).sum()}, higher {(means > 0).sum()}, tied {(means == 0).sum()} "
            f"of {means.size}; lower by > 2 se {(z < -2).sum()}, higher by > 2 se "
            f"{(z > 2).sum()}; mean {means.mean():.4f}"
        )
    lines += ["", "Median CPU seconds, ratios over the 12 cells (min, max)"]
    for a, b in [("ema_warmup", "reference"), ("fold_average", "ema_warmup")]:
        ratio = [
            np.median([runs[e, n, a][s]["seconds"] for s in SEEDS])
            / np.median([runs[e, n, b][s]["seconds"] for s in SEEDS])
            for e, n in cells
        ]
        lines.append(f"{a} / {b}: {min(ratio):.3f} to {max(ratio):.3f}")
    lines += ["", "Spread over 5 initializations on fixed data (sd, bias), prior-weighted"]
    spread = {}
    for line in (HERE / "spread.jsonl").open():
        r = json.loads(line)
        spread[r["example"], r["variant"]] = np.array(r["sd"])
        lines.append(
            f"{r['example']:16} {r['variant']:11} sd {np.round(r['sd'], 4)} "
            f"bias {np.round(r['bias'], 4)}"
        )
    for e in sorted({e for e, _ in spread}):
        ratio = spread[e, "reference"] / spread[e, "ema_warmup"]
        lines.append(f"{e:16} sd ratio reference / ema_warmup {np.round(ratio, 2)}")
    (HERE / "analyze.out").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
