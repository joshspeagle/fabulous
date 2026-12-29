"""Issue #202: the alternative to normal scores, a scale fitted as a function of θ.

Its form is that of the first look, not tuned since. On the pairs, the seeds and the
learner of run.py, with 10,000 pairs and "quantile". Appends one JSON line for each fit to
alternative.jsonl, in the format of run.jsonl with the target "local_scale", and skips the
fits already there.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> [processes]
"""

import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import run

from fabulous.calibration import _settings
from fabulous.calibration._quantile import NormalScores, Quantile, Standardized

OUTPUT = Path(__file__).parent / "alternative.jsonl"
NAMES = ("step", "scale", "edge", "heteroscedastic", "nuisance")


class LocalScale(Quantile):
    # "quantile" on r = (t − m̂(θ))/ŝ(θ), with m̂ the conditional median of t and ŝ that of
    # |t − m̂(θ)|, both fitted on normal scores by the default network, and cutoffs mapped
    # back by m̂(θ) + ŝ(θ) f(θ). ŝ is at least the smallest nonzero |tᵢ − m̂(θᵢ)|, for a θ
    # where an atom holds half of the probability
    def fit(self, theta, t, rng):
        self.center = conditional_median(theta, t, rng)
        residuals = t - self.center.predict(theta)[:, 0]
        self.spread = conditional_median(theta, np.abs(residuals), rng)
        self.floor = np.abs(residuals[residuals != 0]).min()
        return super().fit(theta, residuals / self.scale(theta), rng)

    def scale(self, theta):
        return np.maximum(self.spread.predict(theta)[:, 0], self.floor)

    def predict(self, theta):
        return self.center.predict(theta) + self.scale(theta)[:, None] * super().predict(theta)


def conditional_median(theta, t, rng):
    fitted = Quantile(np.array([0.5]), None)
    fitted.target = NormalScores
    return fitted.fit(theta, t, rng)


def main():
    _settings.METHODS["quantile"] = LocalScale
    run.TARGETS["local_scale"] = Standardized
    done = set()
    if OUTPUT.exists():
        lines = OUTPUT.read_text(encoding="utf-8").splitlines()
        done = {tuple(json.loads(line)[key] for key in run.KEYS) for line in lines}
    jobs = [
        (name, "quantile", 10_000, "network", "local_scale", seed)
        for seed in range(10)
        for name in NAMES
    ]
    jobs = [job for job in jobs if job not in done]
    processes = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    # forked processes inherit the two changes above
    context = multiprocessing.get_context("fork")
    with context.Pool(processes) as pool, OUTPUT.open("a") as file:
        for record in pool.imap_unordered(run.run, jobs):
            file.write(json.dumps(record) + "\n")
            file.flush()


if __name__ == "__main__":
    main()
