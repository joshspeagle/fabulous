"""Issue #202: the coverage near the jump of "step", for both
targets, on the pairs and seeds of run.py with 10,000 pairs and "quantile".

s(θ) is 1 below θ = 0 and 2 above, and the statistic is s(θ)² times a χ²₁ variable. A set
is "off" at θ where its coverage misses the level by more than the bound that
tests/test_calibration_coverage.py sets for the hard cases, on either side.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> > <this directory>/step.out
"""

import numpy as np
from run import TARGETS

from fabulous.calibration._quantile import Quantile
from tests import exact_coverage as ec

SEEDS = range(10)
SHOWN = 0.1  # the half-width in θ of the coverage table


def curves(target):
    # the coverage of each seed's fit, (seeds, θ, levels), and the grid of θ
    Quantile.target = TARGETS[target]
    fits = [ec.calibrate("step", "quantile", 10_000, seed) for seed in SEEDS]
    return np.array([ec.evaluate("step", fit)[0] for fit in fits])


def main():
    theta = ec.example("step")[2][:, 0]
    spacing = theta[1] - theta[0]
    mean, sd = np.array(ec.RECORDED["heteroscedastic", "quantile"])
    bound = mean + 3 * sd
    covered = {target: curves(target) for target in TARGETS}

    print(
        "| level | target | worst | θ of the worst, mean | θ < 0: width above, excess "
        "| θ > 0: width below, deficit | mean absolute error, |θ| < 0.1 | elsewhere |"
    )
    print("|---" * 8 + "|")
    near = np.abs(theta) < SHOWN
    for j, level in enumerate(ec.LEVELS):
        for target, values in covered.items():
            error = values[:, :, j] - level
            worst = error.argmin(axis=1)
            left, right = error[:, theta < 0], error[:, theta > 0]
            # widths in θ, and areas ∫ (error)₊ dθ over the side
            above = spacing * (left > bound[j]).sum(axis=1).mean()
            below = spacing * (-right > bound[j]).sum(axis=1).mean()
            excess = spacing * np.maximum(left[:, near[theta < 0]], 0).sum(axis=1).mean()
            deficit = spacing * np.maximum(-right[:, near[theta > 0]], 0).sum(axis=1).mean()
            absolute = np.abs(error)
            print(
                f"| {level} | {target} | {level + error.min(axis=1).mean():.3f} "
                f"| {theta[worst].mean():+.3f} | {above:.3f}, {excess:.4f} "
                f"| {below:.3f}, {deficit:.4f} "
                f"| {absolute[:, near].mean():.4f} | {absolute[:, ~near].mean():.4f} |"
            )

    print("\nThe mean coverage over the seeds at the points of the grid nearest θ = 0")
    print("| θ | " + " | ".join(f"{t}, {level}" for level in ec.LEVELS for t in TARGETS) + " |")
    print("|---" * (1 + 2 * len(ec.LEVELS)) + "|")
    for i in np.flatnonzero(near):
        row = [covered[t][:, i, j].mean() for j in range(len(ec.LEVELS)) for t in TARGETS]
        print(f"| {theta[i]:+.3f} | " + " | ".join(f"{value:.3f}" for value in row) + " |")


if __name__ == "__main__":
    main()
