"""Aggregate calib_bench.py raw records (results.jsonl) into the tables of the e1 report.

Question, design and result: see calib_bench.py. This script only aggregates: for each
(model, task, candidate, n, level) it prints mean +- sd over seeds of the worst-case local
coverage deficit (nominal - min over grid), the same over the interior (central 80% of
the box in each coordinate), the mean absolute coverage error (MACE), the
mean signed error (bias; > 0 is conservative), the fraction of grid points under-covering
by more than 0.02, the expected-set-size ratio to the oracle set (M1, M2, M4), the
quantile-crossing rate (task a), and fit and predict times in seconds (1 thread).
Then the falsification test: at n = 10,000, level 0.90, M2 and M3, mean deficit over seeds
> 0.03 disqualifies (z = (mean - 0.03) / (sd / sqrt(k))); and fit time > 60 s at n = 50,000.
"""

import json
import sys
from collections import defaultdict

import numpy as np

LEVELS = ("0.68", "0.9", "0.95")
path = sys.argv[1] if len(sys.argv) > 1 else "results.jsonl"
recs = [json.loads(line) for line in open(path)]
groups = defaultdict(list)
for r in recs:
    groups[(r["model"], r["task"], r["cand"], r["n"])].append(r)


def ms(x, fmt="{:.3f}"):
    x = np.asarray(x, float)
    if np.all(np.isnan(x)):
        return "-"
    sd = np.nanstd(x, ddof=1) if len(x) > 1 else 0.0
    return fmt.format(np.nanmean(x)) + "+-" + fmt.replace("+", "").format(sd)


print("model task cand n k level | deficit | deficit_interior | MACE | bias | frac_under | size_ratio | crossing | fit_s | pred_s")
for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3])):
    rs = groups[key]
    for lv in LEVELS:
        print(f"{key[0]} {key[1]} {key[2]:13s} {key[3]:6d} {len(rs)} {lv:4s} | "
              f"{ms([r[lv]['deficit'] for r in rs])} | {ms([r[lv]['deficit_interior'] for r in rs])} | "
              f"{ms([r[lv]['mace'] for r in rs])} | "
              f"{ms([r[lv]['bias'] for r in rs], '{:+.3f}')} | {ms([r[lv]['frac_under'] for r in rs], '{:.2f}')} | "
              f"{ms([r[lv].get('size_ratio', np.nan) for r in rs])} | "
              f"{ms([r.get('crossing', np.nan) for r in rs], '{:.2f}')} | "
              f"{ms([r['fit_s'] for r in rs], '{:.1f}')} | {ms([r['predict_s'] for r in rs], '{:.2f}')}")

print("\nFalsification test (level 0.90, n = 10,000): mean deficit over seeds, z against 0.03")
cands = sorted({(k[1], k[2]) for k in groups})
for task, cand in cands:
    row = []
    verdict = "pass" if any((m, task, cand, 10000) in groups for m in ("M2", "M3")) else "not run"
    for model in ("M2", "M3"):
        rs = groups.get((model, task, cand, 10000), [])
        if not rs:
            row.append(f"{model}: n/a")
            continue
        d = np.array([r["0.9"]["deficit"] for r in rs])
        sd = d.std(ddof=1) if len(d) > 1 else np.nan
        z = (d.mean() - 0.03) / (sd / np.sqrt(len(d)))
        row.append(f"{model}: {d.mean():.3f}+-{sd:.3f} (k={len(d)}, z={z:+.1f})")
        if d.mean() > 0.03:
            verdict = "DISQUALIFIED (coverage)"
    fits = [r["fit_s"] for k, rs in groups.items() if k[1] == task and k[2] == cand and k[3] == 50000 for r in rs]
    tmax = max(fits) if fits else np.nan
    if fits and tmax > 60:
        verdict = "DISQUALIFIED (fit time)" if verdict == "pass" else verdict + " + (fit time)"
    print(f"  task {task} {cand:13s} " + " | ".join(row) + f" | max fit_s at 50k = {tmax:.1f} -> {verdict}")
