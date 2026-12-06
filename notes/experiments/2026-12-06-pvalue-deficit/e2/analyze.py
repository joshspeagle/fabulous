import json, glob, numpy as np
rows = sum((json.load(open(f)) for f in sorted(glob.glob("results_*.json"))), [])
CONF = ["quantile", "pv_default", "pv_pairval", "pv_leaf250", "pv_noES", "pv_mlp"]
names = ["gaussian", "heteroscedastic", "counting"]
def get(name, n, c, key):
    return np.array([r[key] for r in rows if r["name"] == name and r["n"] == n and r["config"] == c])
print("Worst deficit mean (sd over 5 seeds) at levels 0.68/0.90/0.95; bias@0.90 mean; 3*sqrt(a(1-a)/n); disc@0.90; cost/default; n_iter")
for name in names:
    for n in sorted({r["n"] for r in rows if r["name"] == name}):
        base = get(name, n, "pv_default", "cost").mean()
        band = 3 * np.sqrt(0.1 * 0.9 / n)
        print(f"\n{name} n={n}  (bias band ±{band:.4f})")
        for c in CONF:
            w = get(name, n, c, "worst"); b = get(name, n, c, "bias"); d = get(name, n, c, "disconnected")
            if len(w) == 0: continue
            ws = " ".join(f"{m:.3f}({s:.3f})" for m, s in zip(w.mean(0), w.std(0, ddof=1)))
            print(f"  {c:11s} worst {ws}  bias90 {b[:,1].mean():+.4f}({b[:,1].std(ddof=1):.4f})  "
                  f"disc90 {d[:,1].mean():.2f}  disc68/95 {d[:,0].mean():.2f}/{d[:,2].mean():.2f}  "
                  f"cost {get(name,n,c,'cost').mean()/base:.2f}  iter {np.nanmean(get(name,n,c,'n_iter')):.0f}")
        # paired differences at 0.90
        for c in ["pv_pairval", "pv_leaf250", "quantile", "pv_mlp"]:
            diff = get(name, n, c, "worst")[:, 1] - get(name, n, "pv_default", "worst")[:, 1]
            print(f"    {c} - pv_default worst@0.90: {diff.mean():+.3f} (se {diff.std(ddof=1)/np.sqrt(len(diff)):.3f})")
        for c in ["pv_pairval", "pv_mlp"]:
            diff = get(name, n, c, "worst")[:, 1] - get(name, n, "quantile", "worst")[:, 1]
            print(f"    {c} - quantile worst@0.90: {diff.mean():+.3f} (se {diff.std(ddof=1)/np.sqrt(len(diff)):.3f})")
