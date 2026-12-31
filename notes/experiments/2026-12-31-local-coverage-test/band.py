"""Bands for the expected coverage at several levels: Bonferroni and Dvoretzky–Kiefer–Wolfowitz.

python band.py
"""

import numpy as np

from fabulous.diagnostics._regions import _clopper_pearson

N, SEEDS = 1_000, 20_000
half = np.sqrt(np.log(2 / 0.05) / (2 * N))
print(f"{N} pairs: half width of the band of Dvoretzky, Kiefer and Wolfowitz {half:.4f}")
print("half width of the Bonferroni band at coverage 0.5, 0.68, 0.9, 0.95")
for k in (1, 2, 5, 10, 20, 50, 100):
    lower, upper = _clopper_pearson(N * np.array([0.5, 0.68, 0.9, 0.95]), N, 0.025 / k)
    print(f"{k:4d} levels", ((upper - lower) / 2).round(4))
print("probability that a band misses some level, for exact coverage at each")
rng = np.random.default_rng(0)
for k in (5, 10, 20, 50):
    levels = np.linspace(0.4, 0.6, k)
    # sets nested in the level share one uniform p-value; the others are independent
    p = rng.uniform(size=(SEEDS // 10, N, 1))
    nested = (p < levels).sum(axis=1)
    apart = rng.binomial(N, levels, size=(SEEDS, k))
    row = []
    for hits in (nested, apart):
        lower, upper = _clopper_pearson(hits, N, 0.025 / k)
        missed = (lower > levels) | (upper < levels)
        far = np.abs(hits / N - levels) > half
        row += [missed.any(axis=1).mean(), far.any(axis=1).mean()]
    print(
        f"{k:4d} levels: nested, Bonferroni {row[0]:.4f}, DKW {row[1]:.4f}; "
        f"not nested, Bonferroni {row[2]:.4f}, DKW {row[3]:.4f}"
    )
