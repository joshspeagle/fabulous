"""The exact coverage of the sigmoid-basis network (net.MonotoneNet("sigmoid")), and of
the mean of five of them (net.Ensemble), on the
four examples at 2,000, 10,000 and 50,000 pairs and five seeds, by the runner of
notes/experiments/2026-12-06-smooth-pvalue/run.py, appended to coverage.jsonl. Its
setting is fixed here before the run and is not tuned.

Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-06-smooth-pvalue"))
import net
import run

HERE = Path(__file__).parent


def sigmoid_net(random_state=None):
    return net.MonotoneNet("sigmoid", random_state=random_state)


def sigmoid_ensemble(random_state=None):
    return net.Ensemble(random_state=random_state)


if __name__ == "__main__":
    run.ESTIMATORS.update(sigmoid_net=sigmoid_net, sigmoid_ensemble=sigmoid_ensemble)
    run.main(("sigmoid_net", "sigmoid_ensemble"), HERE / "coverage.jsonl")
