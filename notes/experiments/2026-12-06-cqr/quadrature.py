"""Is "conformal"'s mean-coverage deficit on "heteroscedastic_2d" an error of the
measurement? "conformal" is exactly valid marginally over the proposal, so its mean
coverage cannot fall below the level in expectation. This refits it at 50,000 pairs,
seeds 0 to 4, as run.py does, and averages its exact coverage C(θ) over the proposal
in two ways: run.py's equal weights on the 30 × 30 grid with its edges, and the mean
over 200,000 θ drawn from the proposal.

Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import run

from tests import exact_coverage as ec

model, name, grid = ec.example("heteroscedastic_2d")
draws = model.prior.sample(200_000, rng=np.random.default_rng(99))
print("seed | grid, equal weights (0.68, 0.90, 0.95) | 200,000 prior draws")
for seed in ec.SEEDS:
    rng = np.random.default_rng([seed, 50_000])
    theta = model.prior.sample(50_000, rng=rng)
    t = model.evaluate(model.simulate(theta, rng=rng), theta, statistic=name)
    cutoff = run.cutoffs("conformal", theta, t, grid, rng)[0]  # the same at every θ
    on_grid = ec.law_coverage(model.law(grid, statistic=name), np.tile(cutoff, (len(grid), 1)))
    drawn = ec.law_coverage(model.law(draws, statistic=name), np.tile(cutoff, (len(draws), 1)))
    print(seed, np.round(on_grid.mean(0) - ec.LEVELS, 4), np.round(drawn.mean(0) - ec.LEVELS, 4))
