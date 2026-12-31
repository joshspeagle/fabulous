"""Issue #109: `batched.train` against `NeuralQuantile` with the same pairs and seeds.

Prints the largest difference of the fitted scores over a grid, and the CPU time of both.
Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import time

import numpy as np
import torch
from batched import train

from fabulous.calibration._quantile import NormalScores
from fabulous.calibration.backends import NeuralQuantile
from tests import exact_coverage as ec

COPIES = 8


def main() -> None:
    torch.set_num_threads(1)
    for name, n in (("heteroscedastic", 2_000), ("heteroscedastic_2d", 10_000)):
        model, statistic, grid = ec.example(name)
        theta, x, _ = ec.simulate(model, n, 900)
        t = model.statistic(statistic).paired(theta, x)
        z = NormalScores(t).forward(t)
        levels = np.tile(ec.LEVELS, COPIES)
        seeds = np.arange(len(levels))
        start = time.process_time()
        networks = train(
            np.repeat(theta[None], len(levels), 0),
            np.repeat(z[None], len(levels), 0),
            levels,
            seeds,
        )
        batched = time.process_time() - start
        start, worst = time.process_time(), []
        for r in range(3):
            single = NeuralQuantile(float(levels[r]), random_state=r).fit(theta, z)
            worst.append(np.abs(single.predict(grid) - networks.predict(grid)[r]).max())
        alone = (time.process_time() - start) / 3
        print(
            f"{name} n={n}: largest difference {max(worst):.1e} in score, CPU for each network "
            f"{batched / len(levels):.2f} s batched, {alone:.2f} s alone",
            flush=True,
        )


if __name__ == "__main__":
    main()
