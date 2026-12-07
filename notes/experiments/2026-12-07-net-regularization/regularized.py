"""The sigmoid-basis MonotoneNet of notes/experiments/2026-12-06-monotone-net, with the
regularizers of Q-22's ruling (DECISIONS #65) as options, all off by default:

- weight_decay: AdamW's decoupled decay, 1e-4 in the reference;
- plateau: divide the learning rate by 3 when the held-out loss has not improved for 2
  epochs (ReduceLROnPlateau), with early stopping's patience raised to 8 and at most 100
  epochs, so that the schedule has room to act;
- ema: Polyak averaging, an exponential moving average of the weights with this decay
  per step, which the held-out loss, early stopping and the fitted network use;
- ema_warmup (round 2): the average's decay at step t is min(ema, (1 + t)/(10 + t)), the
  warm-up of TensorFlow's ExponentialMovingAverage with num_updates, so that the average
  does not lean toward the initial weights when a fit takes few steps.

Everything else is the reference: 16 sigmoid knots at the 2% to 98% quantiles of the
Gaussianized cutoff, width 0.25, two tanh layers of 64 in θ, learning rate 3e-3, batches
of 1,024, early stopping on the last 10% of rows with patience 5 and at most 40 epochs.
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-06-monotone-net"))

import numpy as np
import torch
from net import CUTOFFS, Gaussianize, MonotoneNet
from sklearn.preprocessing import StandardScaler

from fabulous._arrays import torch_seeded


class RegularizedNet(MonotoneNet):
    def __init__(
        self, weight_decay=1e-4, plateau=False, ema=None, ema_warmup=False, random_state=None
    ):
        super().__init__(
            "sigmoid",
            weight_decay=weight_decay,
            epochs=100 if plateau else 40,
            patience=8 if plateau else 5,
            random_state=random_state,
        )
        self.plateau, self.ema, self.ema_warmup = plateau, ema, ema_warmup

    def fit(self, X, y):
        torch.set_num_threads(1)
        self.classes_ = np.array([0, 1])
        self.gauss_ = Gaussianize().fit(X[:, 0])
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
            trained = self.net_
            averaged = copy.deepcopy(trained) if self.ema else trained
            optimizer = torch.optim.AdamW(
                trained.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
            schedule = (
                torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=1 / 3, patience=2)
                if self.plateau
                else None
            )
            loss = torch.nn.BCEWithLogitsLoss()
            best, state, stale, step = np.inf, None, 0, 0
            for _ in range(self.epochs):
                for batch in torch.randperm(cut).split(self.batch_size):
                    self.net_ = trained
                    optimizer.zero_grad()
                    loss(self._logit(z[batch], theta[batch]), labels[batch]).backward()
                    optimizer.step()
                    if self.ema:
                        step += 1
                        decay = (
                            min(self.ema, (1 + step) / (10 + step)) if self.ema_warmup else self.ema
                        )
                        pairs = zip(averaged.parameters(), trained.parameters(), strict=True)
                        with torch.no_grad():
                            for a, t in pairs:
                                a.mul_(decay).add_(t, alpha=1 - decay)
                self.net_ = averaged
                with torch.no_grad():
                    held = float(loss(self._logit(z[cut:], theta[cut:]), labels[cut:]))
                if schedule is not None:
                    schedule.step(held)
                if held < best - 1e-6:
                    best, stale = held, 0
                    state = {k: v.clone() for k, v in averaged.state_dict().items()}
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
            self.net_ = averaged
            self.net_.load_state_dict(state)
        return self
