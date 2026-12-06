"""#104 verification: worst local deficit, mean bias, disconnected sets and fit cost of
"pvalue" learners vs "quantile", exact coverage on the examples' laws.
Seeds 100-104 fixed in advance (seeds 0 and 1 were used for pilots). Usage: run.py <example>
"""
import sys, json, time
import numpy as np
import common
from common import *

name = sys.argv[1]
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2000, 10000, 50000]
SEEDS = range(100, 105)
CONFIGS = ["quantile", "pv_default", "pv_pairval", "pv_leaf250", "pv_noES", "pv_mlp"]

model0, sn0, grid0 = example(name)
lo, hi = grid0.min(), grid0.max()
fine = np.linspace(lo, hi, 1000)[:, None]
obs_rng = np.random.default_rng(12345)
x_test = model0.simulate(model0.prior.sample(200, rng=obs_rng), rng=obs_rng)
lam = model0.evaluate(np.repeat(x_test, len(fine), axis=0), np.tile(fine, (len(x_test), 1)), statistic=sn0).reshape(len(x_test), -1)
exact_cut = model0.critical_value(fine, LEVELS, statistic=sn0)
exact_runs = runs(lam[:, None, :] <= exact_cut.T[None])  # (200, 3)
print(name, "exact Neyman sets: fraction disconnected per level", (exact_runs > 1).mean(0), flush=True)
weights = np.exp(model0.prior.log_prob(grid0)); weights /= weights.sum()

rows = []
for n in SIZES:
    for seed in SEEDS:
        for config in CONFIGS:
            model, sn, grid, cal, cost = fit_one(name, config, n, seed)
            cov = coverage(name, config, model, sn, grid, cal)
            if config == "quantile":
                inside = lam[:, None, :] <= cal.critical_values(fine, LEVELS).T[None]
            else:
                p = cal._method.pvalues(lam.ravel(), np.tile(fine, (len(x_test), 1))).reshape(lam.shape)
                inside = p[:, None, :] > (1 - LEVELS)[None, :, None]
            r = runs(inside)
            row = dict(name=name, n=n, seed=seed, config=config, cost=cost, n_iter=float(n_iter(cal)),
                       worst=(LEVELS - cov.min(0)).tolist(), bias=(weights @ cov - LEVELS).tolist(),
                       disconnected=(r > 1).mean(0).tolist(), empty=(r == 0).mean(0).tolist())
            rows.append(row)
            print(json.dumps(row), flush=True)
json.dump(rows, open(f"results_{name}.json", "w"))
