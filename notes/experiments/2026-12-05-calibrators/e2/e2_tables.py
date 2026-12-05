"""Tables of the e2 report from e2_results.jsonl (and round_best.jsonl when present).

Question, design and test: hypothesis.md and e2_bench.py. Prints (1) the harness check:
base against e1's hgb_qr_tuned records (same data and fit seeds); (2) per level, mean (sd)
over seeds of the worst-case deficit, the interior deficit, the mean bias and the set-size
ratio, and fit times; (3) the pre-registered test at n = 10k, level 0.90.
"""
import json
import os
from collections import defaultdict

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for f in ("e2_results.jsonl", "round_best.jsonl") if os.path.exists(os.path.join(here, f))
     for l in open(os.path.join(here, f))]
E1 = [json.loads(l) for l in open(os.path.join(here, "..", "e1", "results.jsonl"))]
e1 = {(r["model"], r["n"], r["seed"]): r for r in E1 if r["cand"] == "hgb_qr_tuned"}
diff = [max(abs(r[lv]["deficit"] - e1[(r["model"], r["n"], r["seed"])][lv]["deficit"]) for lv in ("0.68", "0.9", "0.95"))
        for r in R if r["cand"] == "base"]
print(f"harness check: base vs e1 hgb_qr_tuned, {len(diff)} records, max |deficit difference| = {max(diff):.2e}")

g = defaultdict(list)
for r in R:
    g[(r["cand"], r["model"], r["n"])].append(r)
cands = [c for c in ("base", "split_only", "cqr_knn200", "cqr_knn500", "cqr_tree", "cqr_norm_knn200",
                     "cqr_norm_knn500", "round_base", "round_best") if any(k[0] == c for k in g)]
cols = [(m, n) for m in ("M1", "M2", "M3", "M4") for n in (2000, 10000, 50000)]


def cell(c, m, n, f):
    rs = g.get((c, m, n))
    if not rs:
        return f"{'-':>13s}"
    v = np.array([f(r) for r in rs], float)
    if np.all(np.isnan(v)):
        return f"{'-':>13s}"
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():>7.3f}({sd:.3f})"


for lv in ("0.9", "0.95", "0.68"):
    for metric in ("deficit", "deficit_interior", "bias", "size_ratio"):
        print(f"\n== level {lv} {metric}: mean (sd) over seeds; 5 seeds at 2k and 10k, 2 at 50k ==")
        print(f"{'cand':16s}" + "".join(f"{m + '/' + str(n // 1000) + 'k':>14s}" for m, n in cols))
        for c in cands:
            print(f"{c:16s}" + " ".join(cell(c, m, n, lambda r: r[lv].get(metric, np.nan)) for m, n in cols))
print("\n== fit s and crossing rate: mean over seeds ==")
print(f"{'cand':16s}" + "".join(f"{m + '/' + str(n // 1000) + 'k':>14s}" for m, n in cols))
for c in cands:
    print(f"{c:16s}" + " ".join(cell(c, m, n, lambda r: r["fit_s"]) for m, n in cols))
for c in cands:
    print(f"{c + ' cross':16s}" + " ".join(cell(c, m, n, lambda r: r["crossing"]) for m, n in cols))

print("\n== pre-registered test (n = 10k, level 0.90) ==")
for c in cands:
    def mean(m, f):
        rs = g.get((c, m, 10000))
        return np.mean([f(r) for r in rs]) if rs else np.nan
    d2, d3 = mean("M2", lambda r: r["0.9"]["deficit"]), mean("M3", lambda r: r["0.9"]["deficit"])
    sizes = {m: mean(m, lambda r: r["0.9"].get("size_ratio", np.nan)) for m in ("M1", "M2", "M4")}
    f50 = max([r["fit_s"] for k, rs in g.items() if k[0] == c and k[2] == 50000 for r in rs] or [np.nan])
    sd = {m: np.std([r["0.9"]["deficit"] for r in g.get((c, m, 10000), [])], ddof=1) if g.get((c, m, 10000)) else np.nan
          for m in ("M2", "M3")}
    z = {m: ((d2 if m == "M2" else d3) - 0.03) / (sd[m] / np.sqrt(5)) for m in ("M2", "M3")}
    fails = []
    if not (d2 <= 0.03) or not (d3 <= 0.03):
        fails.append("deficit")
    if f50 > 60:
        fails.append("fit time")
    if any(v > 1.15 for v in sizes.values() if np.isfinite(v)):
        fails.append("set size")
    print(f"{c:16s} M2 {d2:.3f} (z={z['M2']:+.1f})  M3 {d3:.3f} (z={z['M3']:+.1f})  size M1/M2/M4 "
          + "/".join(f"{sizes[m]:.3f}" for m in ("M1", "M2", "M4"))
          + f"  max fit 50k {f50:.1f}s -> {'FAIL (' + ', '.join(fails) + ')' if fails else 'PASS'}")
