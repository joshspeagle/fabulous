"""NeuralQuantile with the weight averaging of Q-22's "ema_warmup" (DECISIONS #69): an
exponential moving average of the weights, updated after each step with the decay
min(ema, (1 + t)/(10 + t)) at step t, whose weights are the fitted network. Everything
else is the package's NeuralQuantile as of this experiment's commit: two ReLU layers of
64, 100 epochs, minibatches of 64, Adam at 10⁻³, θ scaled to [0, 1]. It has no early
stopping, so the average is not used to choose an epoch.
"""

import copy
import itertools

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

from fabulous._arrays import as_rng
from fabulous._torch import torch_seeded
from fabulous.calibration.backends import NeuralQuantile


class AveragedQuantile(NeuralQuantile):
    def __init__(self, quantile=0.5, *, ema=0.99, random_state=None):
        super().__init__(quantile, random_state=random_state)
        self.ema = ema

    def fit(self, X, y):
        torch.set_num_threads(1)
        theta, t = np.asarray(X, np.float64), np.asarray(y, np.float64)
        self.scaler_ = MinMaxScaler(clip=True).fit(theta)
        inputs = torch.from_numpy(self.scaler_.transform(theta))
        targets = torch.from_numpy(np.require(t, requirements="W"))
        widths = [theta.shape[1], *self.hidden]
        with torch_seeded(as_rng(self.random_state)):
            layers = []
            for width_in, width_out in itertools.pairwise(widths):
                layers += [torch.nn.Linear(width_in, width_out), torch.nn.ReLU()]
            trained = torch.nn.Sequential(*layers, torch.nn.Linear(widths[-1], 1)).double()
            averaged = copy.deepcopy(trained)
            optimizer = torch.optim.Adam(trained.parameters(), lr=self.learning_rate)
            step = 0
            for _ in range(self.epochs):
                order = torch.randperm(len(t))
                for batch_inputs, batch_targets in zip(
                    torch.split(inputs[order], self.batch_size),
                    torch.split(targets[order], self.batch_size),
                    strict=True,
                ):
                    errors = batch_targets - trained(batch_inputs)[:, 0]
                    loss = torch.maximum(self.quantile * errors, (self.quantile - 1) * errors)
                    optimizer.zero_grad()
                    loss.mean().backward()
                    optimizer.step()
                    step += 1
                    decay = min(self.ema, (1 + step) / (10 + step))
                    with torch.no_grad():
                        for a, w in zip(averaged.parameters(), trained.parameters(), strict=True):
                            a.mul_(decay).add_(w, alpha=1 - decay)
        self.network_ = averaged
        return self


class FoldAveraged(AveragedQuantile):
    """DECISIONS #73: the mean of the predictions of five AveragedQuantile networks,
    each fitted on four of five random folds of the pairs, as CV+ fits them, but with
    no conformal step. Seeds of the folds and networks come from random_state."""

    folds = 5

    def fit(self, X, y):
        theta, t = np.asarray(X, np.float64), np.asarray(y, np.float64)
        rng = as_rng(self.random_state)
        fold = rng.permutation(len(t)) % self.folds
        self.fits_ = [
            AveragedQuantile(self.quantile, ema=self.ema, random_state=rng).fit(
                theta[fold != k], t[fold != k]
            )
            for k in range(self.folds)
        ]
        return self

    def predict(self, X):
        return np.mean([each.predict(X) for each in self.fits_], axis=0)
