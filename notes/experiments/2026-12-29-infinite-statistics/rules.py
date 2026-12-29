"""Candidate rules that read an infinite cutoff from the learners of "quantile".

python rules.py TARGET SEEDS LAW[,LAW] SHARE[,SHARE]

- unit: infinite statistics are fitted as the largest finite target plus 1, and a fit at least
  halfway from the one to the other is infinite.
- top: the same fits, where one at or above the largest finite target is infinite.
- double: unit, with twice the largest target in place of the largest plus 1.
- indicator: the finite cutoffs of unit, infinite where the 1 − α quantile of 1{Λ = ∞},
  fitted by a second network, is at least ½.
"""

import json
import sys

import numpy as np
from laws import GRID, LEVELS, draw, summary

from fabulous.calibration import _quantile
from fabulous.calibration.backends import NeuralQuantile


def fits(theta, target, seed):
    learners = [NeuralQuantile(quantile=level, random_state=seed) for level in LEVELS]
    return np.column_stack([learner.fit(theta, target).predict(GRID) for learner in learners])


name, seeds, laws, shares = sys.argv[1:]
for law in laws.split(","):
    for share in shares.split(","):
        for seed in range(int(seeds)):
            theta, t = draw(law, share, seed)
            finite = np.isfinite(t)
            scale = getattr(_quantile, name)(t[finite])
            z = scale.forward(t)
            largest = z[finite].max()
            unit = fits(theta, np.where(finite, z, largest + 1), seed)
            beyond = max(largest, 1)
            double = fits(theta, np.where(finite, z, largest + beyond), seed)
            indicator = fits(theta, 1.0 - finite, seed)
            for rule, fit, infinite in [
                ("unit", unit, unit >= largest + 0.5),
                ("top", unit, unit >= largest),
                ("double", double, double >= largest + beyond / 2),
                ("indicator", unit, indicator >= 0.5),
            ]:
                cutoffs = np.where(infinite, np.inf, scale.inverse(fit))
                case = {"target": name, "law": law, "share": share, "seed": seed, "rule": rule}
                print(json.dumps(case | summary(law, share, cutoffs)), flush=True)
