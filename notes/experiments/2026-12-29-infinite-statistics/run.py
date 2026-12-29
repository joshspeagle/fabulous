"""The calibrators of the package on the laws of laws.py: prints one JSON line per fit.

python run.py METHOD TARGET SEEDS LAW[,LAW] SHARE[,SHARE]
"""

import json
import sys
import warnings

import numpy as np
from laws import GRID, LEVELS, draw, summary

import fabulous as fab
from fabulous.calibration import _quantile

method, target, seeds, laws, shares = sys.argv[1:]
_quantile.Quantile.target = getattr(_quantile, target)
warnings.simplefilter("ignore", fab.FabulousWarning)
for law in laws.split(","):
    for share in shares.split(","):
        for seed in range(int(seeds)):
            calibrator = fab.Calibrator(method=method, levels=LEVELS, random_state=seed)
            calibrator.fit_statistics(*draw(law, share, seed))
            cutoffs = calibrator.critical_values(GRID, LEVELS)
            case = {"method": method, "target": target, "law": law, "share": share, "seed": seed}
            print(json.dumps(case | summary(law, share, np.asarray(cutoffs))), flush=True)
