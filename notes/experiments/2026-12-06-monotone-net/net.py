"""MonotoneNet with a choice of basis in z (issue #30), otherwise e1's network unchanged
(notes/experiments/2026-12-06-pvalue-deficit/e1/smooth.py: the Gaussianized cutoff z,
16 knots at the 2% to 98% quantiles of z, width 0.25, two tanh layers of 64 in θ,
AdamW with weight decay 10⁻⁴, early stopping on the last 10% of rows, patience 5).

The negative log-odds −logit Ĝ(τ ∣ θ) is s(θ)z + Σₖ cₖ(θ) bₖ(z) with s, cₖ ≥ 0 and each
bₖ increasing in z, so Ĝ is non-increasing in τ for any basis of increasing functions:

- "convex" (e1): bₖ = softplus((z − κₖ)/h). Each is convex, so the log-odds is concave
  in z. The log-odds of a normal survival function, log((1 − Φ(x))/Φ(x)), is convex in
  its lower tail (about x²/2 as x → −∞) and concave in its upper tail, so this basis
  cannot follow it there.
- "both": the convex terms and as many concave ones, −softplus(−(z − κₖ)/h), so the
  log-odds can bend either way.
- "sigmoid": bₖ = sigmoid((z − κₖ)/h), increasing steps whose curvature changes sign.
"""

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler

from fabulous._arrays import torch_seeded

KNOTS = 16
CUTOFFS = 5  # the rows of each pair, laid out together by PValue.fit


class Gaussianize:
    # an increasing map of τ, z = Φ⁻¹(F̂(τ)), F̂ the pooled ECDF interpolated (e1)
    def fit(self, tau):
        self.points = np.quantile(tau, np.linspace(0, 1, 1001))
        self.points = np.maximum.accumulate(self.points + np.arange(1001) * 1e-12)
        return self

    def __call__(self, tau):
        from scipy import stats

        u = np.interp(tau, self.points, np.linspace(0, 1, 1001))
        return stats.norm.ppf(np.clip(u, 5e-4, 1 - 5e-4))


class Standardize:
    # an increasing map of τ, (τ − median) / IQR, the scale "quantile" fits on (#101)
    def fit(self, tau):
        self.center = np.median(tau)
        self.scale = np.subtract(*np.percentile(tau, [75, 25]))
        return self

    def __call__(self, tau):
        return (np.asarray(tau, np.float64) - self.center) / self.scale


class MonotoneNet(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        basis="convex",
        hidden=64,
        epochs=40,
        batch_size=1024,
        learning_rate=3e-3,
        weight_decay=1e-4,
        patience=5,
        knots=KNOTS,
        width=0.25,
        gaussianize=True,
        random_state=None,
    ):
        self.gaussianize = gaussianize
        self.basis, self.hidden, self.epochs = basis, hidden, epochs
        self.knots, self.width = knots, width
        self.batch_size, self.learning_rate = batch_size, learning_rate
        self.weight_decay, self.patience, self.random_state = weight_decay, patience, random_state

    def _terms(self):
        return 2 * self.knots if self.basis == "both" else self.knots

    def _logit(self, z, theta):
        softplus = torch.nn.functional.softplus
        out = self.net_(theta)
        a, s, c = out[:, 0], softplus(out[:, 1]), softplus(out[:, 2:])
        shifted = (z[:, None] - self.knots_) / self.width_
        if self.basis == "convex":
            basis = softplus(shifted)
        elif self.basis == "both":
            basis = torch.cat([softplus(shifted), -softplus(-shifted)], dim=1)
        else:
            basis = torch.sigmoid(shifted)
        return a - s * z - (c * basis).sum(axis=1)

    def fit(self, X, y):
        torch.set_num_threads(1)
        self.classes_ = np.array([0, 1])
        self.gauss_ = Gaussianize().fit(X[:, 0]) if self.gaussianize else Standardize().fit(X[:, 0])
        self.scaler_ = StandardScaler().fit(X[:, 1:])
        z = torch.from_numpy(self.gauss_(X[:, 0]))
        theta = torch.from_numpy(self.scaler_.transform(X[:, 1:]))
        labels = torch.from_numpy(np.asarray(y, np.float64))
        self.knots_ = torch.from_numpy(np.quantile(z.numpy(), np.linspace(0.02, 0.98, self.knots)))
        self.width_ = self.width
        cut = int(len(y) * 0.9)
        cut -= cut % CUTOFFS
        with torch_seeded(np.random.default_rng(self.random_state)):
            p, h = X.shape[1] - 1, self.hidden
            self.net_ = torch.nn.Sequential(
                torch.nn.Linear(p, h),
                torch.nn.Tanh(),
                torch.nn.Linear(h, h),
                torch.nn.Tanh(),
                torch.nn.Linear(h, 2 + self._terms()),
            ).double()
            optimizer = torch.optim.AdamW(
                self.net_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
            loss = torch.nn.BCEWithLogitsLoss()
            best, state, stale = np.inf, None, 0
            for _ in range(self.epochs):
                for batch in torch.randperm(cut).split(self.batch_size):
                    optimizer.zero_grad()
                    loss(self._logit(z[batch], theta[batch]), labels[batch]).backward()
                    optimizer.step()
                with torch.no_grad():
                    held = float(loss(self._logit(z[cut:], theta[cut:]), labels[cut:]))
                if held < best - 1e-6:
                    best, stale = held, 0
                    state = {k: v.clone() for k, v in self.net_.state_dict().items()}
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
            self.net_.load_state_dict(state)
        return self

    def predict_proba(self, X):
        z = torch.from_numpy(self.gauss_(X[:, 0]))
        theta = torch.from_numpy(self.scaler_.transform(X[:, 1:]))
        with torch.no_grad():
            g = torch.sigmoid(self._logit(z, theta)).numpy()
        return np.column_stack([1 - g, g])


class ExactLabels(MonotoneNet):
    # the same network fitted to the exact G(τ ∣ θ) of each row in place of its 0/1 label,
    # so what bias remains comes from the network and its fit, not the labels' noise
    def __init__(
        self, law=None, basis="convex", epochs=40, patience=5, hidden=64, random_state=None
    ):
        super().__init__(
            basis, hidden=hidden, epochs=epochs, patience=patience, random_state=random_state
        )
        self.law = law

    def fit(self, X, y):
        return super().fit(X, 1 - self.law(X[:, 1:]).cdf(X[:, 0]))


class Ensemble(ClassifierMixin, BaseEstimator):
    # the mean Ĝ of five sigmoid-basis networks with independent initializations and
    # batch orders; a mean of non-increasing functions of τ is non-increasing
    def __init__(self, members=5, random_state=None):
        self.members, self.random_state = members, random_state

    def fit(self, X, y):
        seeds = np.random.default_rng(self.random_state).integers(2**32, size=self.members)
        self.nets_ = [MonotoneNet("sigmoid", random_state=int(s)).fit(X, y) for s in seeds]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.nets_], axis=0)
