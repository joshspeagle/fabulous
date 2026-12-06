"""Two learners smooth in (τ, θ) and non-increasing in τ, for Q-20, measured on the runs
of run.py and appended to monotone.jsonl.

- "monotone_net": e1's MonotoneNet (notes/experiments/2026-12-06-pvalue-deficit/e1/
  smooth.py), unchanged: logit Ĝ is a(θ) − s(θ)z − Σ cₖ(θ) softplus((z − κₖ)/h) with s,
  cₖ ≥ 0, so it is non-increasing in τ by construction. Needs PyTorch.
- "mlp_rearranged": run.py's MLP with its Ĝ rearranged in τ (Chernozhukov, Fernández-Val
  & Galichon 2010), as "quantile" rearranges across levels. At each θ queried, Ĝ is
  evaluated at 64 evenly spaced quantiles of the training cutoffs, from their minimum to
  their maximum, sorted to be non-increasing, and interpolated linearly in τ (held
  constant outside that range, which the package's bisection does not leave).
  Scikit-learn only. A first trial grid of midpoint quantiles stopped short of the
  extremes; Ĝ held flat beyond it never reached α = 0.05 at some θ, giving infinite
  critical values, so the grid was widened before the run.

Both settings are fixed here before any run and are not tuned.

Run from the repository root: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
"""

import sys
from pathlib import Path

import numpy as np
import run
from sklearn.base import BaseEstimator, ClassifierMixin, clone

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-06-pvalue-deficit" / "e1"))
import smooth

POINTS = 64


class Rearranged(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, random_state=None):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = clone(self.estimator)
        self.model_.set_params(mlpclassifier__random_state=self.random_state)
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        self.grid_ = np.unique(np.quantile(X[:, 0], np.linspace(0, 1, POINTS)))
        return self

    def predict_proba(self, X):
        k = len(self.grid_)
        queries = np.column_stack([np.tile(self.grid_, len(X)), np.repeat(X[:, 1:], k, axis=0)])
        column = int(np.flatnonzero(self.classes_ == 1)[0])
        survival = self.model_.predict_proba(queries)[:, column].reshape(len(X), k)
        survival = -np.sort(-survival, axis=1)
        # linear interpolation of each row's sorted Ĝ at its own τ
        right = np.clip(np.searchsorted(self.grid_, X[:, 0]), 1, k - 1)
        left = right - 1
        width = self.grid_[right] - self.grid_[left]
        weight = np.clip((X[:, 0] - self.grid_[left]) / width, 0, 1)
        rows = np.arange(len(X))
        g = (1 - weight) * survival[rows, left] + weight * survival[rows, right]
        return np.column_stack([1 - g, g]) if column == 1 else np.column_stack([g, 1 - g])


def mlp_rearranged():
    return Rearranged(run.mlp())


if __name__ == "__main__":
    # "mlp_rearranged" was stopped by Josh's ruling on Q-20 (README); its partial
    # records were discarded; the class is kept as it was run, and this block
    # no longer runs it
    run.ESTIMATORS.update(monotone_net=smooth.MonotoneNet)
    run.main(("monotone_net",), run.HERE / "monotone.jsonl")
