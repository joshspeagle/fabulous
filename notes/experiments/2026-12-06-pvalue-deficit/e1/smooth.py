"""Learners smooth in (τ, θ) for the "pvalue" calibrator (coordinator's added cause), and
the evaluation of any "pvalue" calibrator through its p-values, which needs no
monotonicity.

MonotoneNet: logit Ĝ(τ ∣ θ) = a(θ) − s(θ) z − Σₖ cₖ(θ) softplus((z − κₖ)/h), where z is τ
Gaussianized by the pooled empirical CDF of the training cutoffs (an increasing map), the
κₖ are 16 knots at the pooled quantiles of z, and s, cₖ = softplus(network outputs) ≥ 0, so
Ĝ is smooth and non-increasing in τ by construction (issue #30's "non-negative weights on
a τ path"). The network of θ is an MLP with two tanh layers of 64, trained with Adam,
weight decay and early stopping on held-out whole pairs (the last 10% of rows; PValue.fit
lays a pair's rows out together).

MLP: scikit-learn's MLPClassifier on (z, standardized θ), two tanh layers of 32 with L2
penalty, smooth but not monotone in τ; its sets come from the p-values.
"""

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fabulous._arrays import torch_seeded
from fabulous.calibration import _methods

KNOTS = 16


class Gaussianize:
    # an increasing map of τ, z = Φ⁻¹(F̂(τ)), F̂ the pooled ECDF interpolated
    def fit(self, tau):
        self.points = np.quantile(tau, np.linspace(0, 1, 1001))
        self.points = np.maximum.accumulate(self.points + np.arange(1001) * 1e-12)
        return self

    def __call__(self, tau):
        u = np.interp(tau, self.points, np.linspace(0, 1, 1001))
        return stats.norm.ppf(np.clip(u, 5e-4, 1 - 5e-4))


class MonotoneNet(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=64, epochs=40, batch_size=1024, learning_rate=3e-3,
                 weight_decay=1e-4, patience=5, random_state=None):
        self.hidden, self.epochs, self.batch_size = hidden, epochs, batch_size
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.patience, self.random_state = patience, random_state

    def _logit(self, z, theta):
        torch = self.torch
        out = self.net_(theta)
        a, s, c = out[:, 0], torch.nn.functional.softplus(out[:, 1]), out[:, 2:]
        c = torch.nn.functional.softplus(c)
        basis = torch.nn.functional.softplus((z[:, None] - self.knots_) / self.width_)
        return a - s * z - (c * basis).sum(axis=1)

    def fit(self, X, y):
        import torch

        self.torch = torch
        torch.set_num_threads(1)
        self.classes_ = np.array([0, 1])
        self.gauss_ = Gaussianize().fit(X[:, 0])
        self.scaler_ = StandardScaler().fit(X[:, 1:])
        z = torch.from_numpy(self.gauss_(X[:, 0]))
        th = torch.from_numpy(self.scaler_.transform(X[:, 1:]))
        yy = torch.from_numpy(np.asarray(y, np.float64))
        self.knots_ = torch.from_numpy(np.quantile(z.numpy(), np.linspace(0.02, 0.98, KNOTS)))
        self.width_ = 0.25
        cut = int(len(y) * 0.9)
        cut -= cut % _methods._CUTOFFS
        rng = np.random.default_rng(self.random_state)
        with torch_seeded(rng):
            p = X.shape[1] - 1
            h = self.hidden
            self.net_ = torch.nn.Sequential(
                torch.nn.Linear(p, h), torch.nn.Tanh(), torch.nn.Linear(h, h), torch.nn.Tanh(),
                torch.nn.Linear(h, 2 + KNOTS),
            ).double()
            opt = torch.optim.AdamW(self.net_.parameters(), lr=self.learning_rate,
                                    weight_decay=self.weight_decay)
            loss = torch.nn.BCEWithLogitsLoss()
            best, state, stale = np.inf, None, 0
            for _ in range(self.epochs):
                order = torch.randperm(cut)
                for idx in order.split(self.batch_size):
                    opt.zero_grad()
                    loss(self._logit(z[idx], th[idx]), yy[idx]).backward()
                    opt.step()
                with torch.no_grad():
                    val = float(loss(self._logit(z[cut:], th[cut:]), yy[cut:]))
                if val < best - 1e-6:
                    best, stale = val, 0
                    state = {k: v.clone() for k, v in self.net_.state_dict().items()}
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
            self.net_.load_state_dict(state)
        self.n_iter_ = _ + 1
        return self

    def predict_proba(self, X):
        torch = self.torch
        z = torch.from_numpy(self.gauss_(X[:, 0]))
        th = torch.from_numpy(self.scaler_.transform(X[:, 1:]))
        with torch.no_grad():
            g = torch.sigmoid(self._logit(z, th)).numpy()
        return np.column_stack([1 - g, g])


class GaussianizeFirst(BaseEstimator):
    # a transformer: column 0 Gaussianized, the rest standardized
    def fit(self, X, y=None):
        self.g_ = Gaussianize().fit(X[:, 0])
        self.s_ = StandardScaler().fit(X[:, 1:])
        return self

    def transform(self, X):
        return np.column_stack([self.g_(X[:, 0]), self.s_.transform(X[:, 1:])])


def monotone_net(dim=1):
    return MonotoneNet()


def mlp(dim=1):
    return make_pipeline(
        GaussianizeFirst(),
        MLPClassifier((32, 32), activation="tanh", alpha=1e-3, batch_size=1024,
                      learning_rate_init=3e-3, max_iter=40, early_stopping=False),
    )
