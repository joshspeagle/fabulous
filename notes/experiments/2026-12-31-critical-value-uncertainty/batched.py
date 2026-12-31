"""Issue #109: many default networks of "quantile" trained at once.

`NeuralQuantile` spends most of its time on the overhead of each small step. `train` runs R
networks side by side, each with its own pairs, level and seed, by batched matrix products and
a gradient written out by hand. Each network repeats what `NeuralQuantile` does with the same
seed: the initialization, the minibatch order, Adam, the moving average of the weights and the
final shift. `check.py` compares the two.
"""

import itertools
import math

import numpy as np
import numpy.typing as npt
import torch
from sklearn.preprocessing import MinMaxScaler

from fabulous._torch import torch_seed

FloatArray = npt.NDArray[np.float64]
WIDTHS, EPOCHS, RATE, AVERAGE = (64, 64), 100, 1e-3, 0.99
BETAS, EPSILON = (0.9, 0.999), 1e-8


class Networks:
    """R fitted networks: the weights Wₗ (R, in, out), the biases bₗ (R, 1, out), the scalers."""

    def __init__(self, weights: list[torch.Tensor], scalers: list[MinMaxScaler]):
        self.weights, self.scalers = weights, scalers

    def features(self, theta: FloatArray) -> torch.Tensor:
        """The last hidden layer's values at θ (m, d), shape (R, m, 64)."""
        scaled = np.stack([scaler.transform(theta) for scaler in self.scalers])
        h = torch.from_numpy(scaled)
        for layer in range(len(WIDTHS)):
            h = torch.baddbmm(self.weights[2 * layer + 1], h, self.weights[2 * layer]).relu_()
        return h

    def predict(self, theta: FloatArray) -> FloatArray:
        """The fitted quantiles at θ (m, d), shape (R, m)."""
        out = torch.baddbmm(self.weights[-1], self.features(theta), self.weights[-2])
        return np.asarray(out[..., 0].numpy(), np.float64)


def _initial(dim: int, generator: torch.Generator) -> list[torch.Tensor]:
    # the draws of torch.nn.Linear, in float32 and then doubled in precision, as the package
    parameters, widths = [], [dim, *WIDTHS, 1]
    for width_in, width_out in itertools.pairwise(widths):
        bound = 1 / math.sqrt(width_in)
        for shape in ((width_out, width_in), (width_out,)):
            draws = torch.empty(shape, dtype=torch.float32)
            draws.uniform_(-bound, bound, generator=generator)
            parameters.append(draws.double().T if len(shape) == 2 else draws.double()[None])
    return parameters


@torch.no_grad()
def train(
    theta: FloatArray, targets: FloatArray, levels: FloatArray, seeds: npt.NDArray[np.int64]
) -> Networks:
    """Fit network r to the pairs θ[r] (n, d) and targets[r] (n,) at levels[r] with seeds[r].

    Args:
        theta: the parameters, shape (R, n, d).
        targets: the normal scores of the statistic, shape (R, n).
        levels: the level q of each network, shape (R,).
        seeds: the integer `random_state` of each network, shape (R,).

    Returns:
        The R networks, each after the shift to the q-quantile of its residuals.
    """
    count, n, dim = theta.shape
    size = max(64, -(-n // 32))
    rate = RATE * math.sqrt(size / 64)
    scalers = [MinMaxScaler(clip=True).fit(own) for own in theta]
    x = torch.from_numpy(
        np.stack([scaler.transform(own) for scaler, own in zip(scalers, theta, strict=True)])
    )
    y = torch.from_numpy(targets.copy())[..., None]
    q = torch.from_numpy(levels.copy())[:, None, None]
    generators = [
        torch.Generator().manual_seed(torch_seed(np.random.default_rng(int(seed))))
        for seed in seeds
    ]
    starts = [_initial(dim, generator) for generator in generators]
    weights = [torch.stack(parts) for parts in zip(*starts, strict=True)]
    means = [weight.clone() for weight in weights]
    first = [torch.zeros_like(weight) for weight in weights]
    second = [torch.zeros_like(weight) for weight in weights]
    rows = torch.arange(count)[:, None]
    step = 0
    for _ in range(EPOCHS):
        order = torch.stack([torch.randperm(n, generator=g) for g in generators])
        shuffled, answers = x[rows, order], y[rows, order]
        for start in range(0, n, size):
            batch, answer = shuffled[:, start : start + size], answers[:, start : start + size]
            gradients = _gradients(weights, batch, answer, q)
            step += 1
            torch._foreach_lerp_(first, gradients, 1 - BETAS[0])
            torch._foreach_mul_(second, BETAS[1])
            torch._foreach_addcmul_(second, gradients, gradients, 1 - BETAS[1])
            scale = torch._foreach_sqrt(second)
            torch._foreach_div_(scale, math.sqrt(1 - BETAS[1] ** step))
            torch._foreach_add_(scale, EPSILON)
            torch._foreach_addcdiv_(weights, first, scale, -rate / (1 - BETAS[0] ** step))
            decay = min(AVERAGE, (1 + step) / (10 + step))
            torch._foreach_lerp_(means, weights, 1 - decay)
    networks = Networks(means, scalers)
    fitted = np.stack(
        [
            Networks([mean[[r]] for mean in means], [scalers[r]]).predict(theta[r])[0]
            for r in range(count)
        ]
    )
    shifts = [
        np.quantile(own, level, method="inverted_cdf")
        for own, level in zip(targets - fitted, levels, strict=True)
    ]
    means[-1] += torch.tensor(np.array(shifts))[:, None, None]
    return networks


def _gradients(
    weights: list[torch.Tensor], x: torch.Tensor, y: torch.Tensor, q: torch.Tensor
) -> list[torch.Tensor]:
    # of the mean pinball loss over the minibatch, for each network
    w1, b1, w2, b2, w3, b3 = weights
    h1 = torch.baddbmm(b1, x, w1).relu_()
    h2 = torch.baddbmm(b2, h1, w2).relu_()
    errors = y - torch.baddbmm(b3, h2, w3)
    # torch.maximum shares the gradient equally at a tie, which has probability zero
    d3 = torch.where(errors > 0, -q, 1 - q) / x.shape[1]
    d2 = torch.bmm(d3, w3.mT).mul_(h2 > 0)
    d1 = torch.bmm(d2, w2.mT).mul_(h1 > 0)
    return [
        torch.bmm(x.mT, d1), d1.sum(1, keepdim=True),
        torch.bmm(h1.mT, d2), d2.sum(1, keepdim=True),
        torch.bmm(h2.mT, d3), d3.sum(1, keepdim=True),
    ]  # fmt: skip
