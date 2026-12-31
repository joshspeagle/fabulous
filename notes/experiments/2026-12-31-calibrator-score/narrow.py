"""How much the score loses to a coverage error at θ where the law of the statistic is narrow
compared with the spread of all the statistics (#234). README.md gives the design.

Run from the repository root:
PYTHONPATH=src python notes/experiments/2026-12-31-calibrator-score/narrow.py
"""

import numpy as np
from scipy import stats

from fabulous.calibration._quantile import pinball_loss

N = 400_000
LEVEL = 0.9
WIDTHS = (1, 0.3, 0.1, 0.03, 0.01)
# the coverage in the narrow half of the θ and in the wide half
COVERAGES = ((0.7, 0.9), (0.9, 0.85))


def main():
    rng = np.random.default_rng(0)
    quantile = stats.chi2(1).ppf
    z, shift = rng.chisquare(1, N), 6 * rng.random(N)
    narrow = np.arange(N) % 2 == 0

    def loss(width, in_narrow, in_wide):
        scale = np.where(narrow, width, 1)
        cutoffs = shift + scale * np.where(narrow, quantile(in_narrow), quantile(in_wide))
        return pinball_loss(shift + scale * z, cutoffs[:, None], np.array([LEVEL]))

    for width in WIDTHS:
        exact = loss(width, LEVEL, LEVEL)
        excess = [1e4 * (loss(width, *coverages) - exact) for coverages in COVERAGES]
        print(f"width {width:<5}" + "".join(f"{value:8.1f}" for value in excess))


if __name__ == "__main__":
    main()
