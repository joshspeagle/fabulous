"""Two comparisons of the pairs of `"quantile_conformal"` with its cutoffs.

`python conformal.py CASE N SEEDS` prints in how many fits the check warns, and the exact
coverage over each range it names, when a pair counts where the calibrator's own set, which
four of the five folds fitted with the pair, misses its θ, and when each pair is compared with
the prediction of the fold that left it out, shifted by the 90% conformal rank of all the
out-of-fold scores.
"""

import sys
import warnings

import numpy as np
from rates import LEVEL, covered, fit

import fabulous as fab
from fabulous.calibration._conformal import _FOLDS, QuantileConformal, _conformal_cutoffs
from fabulous.calibration._misfit import Misfit

seen = {}
fit_folds = QuantileConformal.fit


def fit_kept(self, theta, t, rng):
    # the statistics, and the folds from the draw that the fit is about to make
    state = rng.bit_generator.state
    order = rng.permutation(len(t))
    rng.bit_generator.state = state
    seen["folds"], seen["t"] = order[: len(t) // _FOLDS * _FOLDS].reshape(_FOLDS, -1), t
    return fit_folds(self, theta, t, rng)


def main(case, n, seeds):
    warnings.simplefilter("ignore", fab.FabulousWarning)
    QuantileConformal.fit = fit_kept
    coverage = {"own sets": [], "held-out predictions": []}
    for seed in range(seeds):
        calibrator, law, theta, x = fit(case, "quantile_conformal", n, seed)
        method, t = calibrator._method, seen["t"]
        shift = _conformal_cutoffs(np.sort(np.concatenate(method.scores)[:, 0]), method.levels)
        held_out = np.full(n, np.inf)
        for fold, fitted in zip(seen["folds"], method.fits, strict=True):
            held_out[fold] = fitted.predict(theta[fold])[:, 0] + shift
        for name, beyond in zip(
            coverage, (~calibrator.contains(theta, x), t > held_out), strict=True
        ):
            rng = np.random.default_rng(seed)
            misfit = Misfit.from_pairs(theta, beyond[:, None], np.array([LEVEL]), rng)
            if misfit.excess.any():
                coverage[name].append(covered(calibrator, law, misfit.bounds))
    for name, values in coverage.items():
        ranges = "; coverage there:" if values else ""
        ranges += "".join(f" {value:.2f}" for value in values)
        print(f"{case}, {name}: {len(values)} of {seeds} fits warn{ranges}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
