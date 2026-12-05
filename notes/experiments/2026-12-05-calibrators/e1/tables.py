"""Pivot tables of the e1 report from results.jsonl and smooth.jsonl (seeds 0-4 of each).

Question, design and result: see calib_bench.py. Prints, per level and metric, the mean (sd)
over seeds at n = 10,000 and 50,000 for M1-M4; the n = 2,000 deficits; fit and predict times
(max over models of the per-model mean, 1 thread); quantile-crossing rates; set-size ratios.
Task (b) rows are shown for the classifier / CDF candidates, task (a) for the others.
"""
import json
from collections import defaultdict

import numpy as np

R = [json.loads(l) for f in ("results.jsonl", "smooth.jsonl") for l in open(f)]
R = [r for r in R if r["seed"] <= 4]
g = defaultdict(list)
for r in R:
    g[(r["cand"], r["task"], r["model"], r["n"])].append(r)
B = ("hgb_clf", "hgb_clf_tuned", "hgb_clf_lf2iaug", "nn_cdf")
cands = ["split_conf", "part_conf", "linear_qr", "hgb_qr", "hgb_qr_tuned", "hgb_qr_smooth", "catboost_qr",
         "nn_qr", "hgb_clf", "hgb_clf_tuned", "hgb_clf_lf2iaug", "nn_cdf"]
task = lambda c: "b" if c in B else "a"
cols = [(m, n) for m in ("M1", "M2", "M3", "M4") for n in (10000, 50000)]
for lv in ("0.9", "0.95", "0.68"):
    for metric in ("deficit", "deficit_interior", "bias", "frac_under"):
        print(f"\n== level {lv} {metric}: mean (sd) over seeds [k] ==")
        print(f"{'cand':16s}" + "".join(f"{m + '/' + str(n // 1000) + 'k':>17s}" for m, n in cols))
        for c in cands:
            row = f"{c:16s}"
            for m, n in cols:
                rs = g.get((c, task(c), m, n))
                if not rs:
                    row += f"{'-':>17s}"
                    continue
                v = np.array([r[lv][metric] for r in rs])
                sd = v.std(ddof=1) if len(v) > 1 else 0.0
                row += f"{v.mean():>9.3f}({sd:.3f})[{len(v)}]"
            print(row)
print("\n== n = 2,000, level 0.9 deficit: M1 M2 M3 M4 ==")
for c in cands:
    print(f"{c:16s}" + "".join(f"{np.mean([r['0.9']['deficit'] for r in g[(c, task(c), m, 2000)]]):>8.3f}"
                              for m in ("M1", "M2", "M3", "M4")))
print("\n== fit s at n = 2k/10k/50k (max over models of mean), max predict s, crossing rate (max over models) ==")
for c in cands:
    ft, cr = [], []
    for n in (2000, 10000, 50000):
        f = [np.mean([r["fit_s"] for r in g[(c, task(c), m, n)]]) for m in ("M1", "M2", "M3", "M4") if g.get((c, task(c), m, n))]
        x = [np.mean([r["crossing"] for r in g[(c, "a", m, n)]]) for m in ("M1", "M2", "M3", "M4") if g.get((c, "a", m, n))]
        ft.append(max(f) if f else np.nan)
        cr.append(max(x) if x else np.nan)
    pt = max(np.mean([r["predict_s"] for r in rs]) for k, rs in g.items() if k[0] == c and k[1] == task(c))
    print(f"{c:16s} fit {ft[0]:6.1f} {ft[1]:6.1f} {ft[2]:6.1f} | predict {pt:5.2f} | crossing {cr[0]:.3f} {cr[1]:.3f} {cr[2]:.3f}")
print("\n== expected set size / oracle set size, level 0.9, n = 10k: M1 M2 M4 ==")
for c in cands:
    print(f"{c:16s}" + "".join(f"{np.mean([r['0.9']['size_ratio'] for r in g[(c, task(c), m, 10000)]]):>8.3f}"
                              if g.get((c, task(c), m, 10000)) else "       -" for m in ("M1", "M2", "M4")))
