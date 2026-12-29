"""Issue #104, part 6 of the diagnosis: the worst deficit along the training of
`NeuralMonotone` on `heteroscedastic_2d`, without early stopping. Appends one JSON line for
each fit to trajectory.jsonl.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> <pairs> <epochs> <seed> [<seed> ...]
"""

import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import torch

from fabulous.calibration import _pvalue
from fabulous.calibration._networks import NeuralMonotone
from tests import exact_coverage as ec

HERE = Path(__file__).parent
NAME, LEVEL = "heteroscedastic_2d", 0.9
MODEL, STATISTIC, GRID = ec.example(NAME)
CORNERS = (np.abs(GRID) == 5).all(axis=1)
DEFAULTS = dict(NeuralMonotone.__init__.__kwdefaults__)


class Traced(NeuralMonotone):
    # calls self.trace once for each epoch, where the averaged network's held-out loss is
    # taken: the one evaluation of the logits without gradients inside the training
    trace = None

    def _logit(self, terms, z):
        logits = super()._logit(terms, z)
        if self.trace is not None and not torch.is_grad_enabled():
            trace, self.trace = self.trace, None
            trace(logits)
            self.trace = trace
        return logits


def run(job):
    n, epochs, seed = job
    torch.set_num_threads(1)
    NeuralMonotone.__init__.__kwdefaults__.update(epochs=epochs, patience=10**6)
    theta, x, rng = ec.simulate(MODEL, n, seed)
    t = MODEL.statistic(STATISTIC).paired(theta, x)
    method = _pvalue.PValue(np.array([]), None)
    law = MODEL.law(GRID, statistic=STATISTIC)
    path = []

    class Model(Traced):
        def _train(self, z, theta, targets, validation, generator):
            loss = torch.nn.BCEWithLogitsLoss()
            method.model, method.checked = self, None

            def trace(logits):
                cutoffs = method.critical_values(GRID, np.array([LEVEL]))
                deficit = LEVEL - ec.law_coverage(law, cutoffs)[:, 0]
                row = (
                    float(loss(logits, validation[2])),
                    deficit.max(),
                    deficit[CORNERS].mean(),
                    np.sqrt((deficit**2).mean()),
                )
                path.append([round(float(value), 6) for value in row])

            self.trace = trace
            super()._train(z, theta, targets, validation, generator)
            self.trace = None

    _pvalue.NeuralMonotone = Model
    method.fit(theta, t, rng)
    # the epoch whose weights the present rule keeps, as in NeuralMonotone._train
    best, stale, kept = np.inf, 0, 0
    for epoch, (value, *_) in enumerate(path[: DEFAULTS["epochs"]]):
        if value < best - 1e-6:
            best, stale, kept = value, 0, epoch
        else:
            stale += 1
            if stale >= DEFAULTS["patience"]:
                break
    return {"n": n, "epochs": epochs, "seed": seed, "kept": kept + 1, "path": path}


def main():
    n, epochs, *seeds = map(int, sys.argv[1:])
    with (
        multiprocessing.get_context("spawn").Pool(2) as pool,
        (HERE / "trajectory.jsonl").open("a", encoding="utf-8") as output,
    ):
        for record in pool.imap_unordered(run, [(n, epochs, seed) for seed in seeds]):
            print(json.dumps(record), file=output, flush=True)


if __name__ == "__main__":
    main()
