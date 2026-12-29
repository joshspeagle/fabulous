"""How much a float32 network's value changes between one pair and a batch.

python rounding.py

In units of roundoff of float32 (2⁻²³), relative to the value's size as in the tolerance of a
discrete statistic: |v|, or the median of the distinct |tᵢ| if larger. One line per network.
"""

import numpy as np
import torch
from scipy import stats

UNIT = 2.0**-23


def network(seed, width, trained):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, width),
        torch.nn.ReLU(),
        torch.nn.Linear(width, width),
        torch.nn.ReLU(),
        torch.nn.Linear(width, 1),
    )
    if not trained:
        return model
    # regression on the log-likelihood ratio of a Poisson count x at mean θ
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(1500):
        theta = rng.uniform(1, 9, 512)
        x = rng.poisson(theta)
        ratio = stats.poisson.logpmf(x, np.maximum(x, 1e-9)) - stats.poisson.logpmf(x, theta)
        target = torch.tensor(2 * ratio, dtype=torch.float32)
        loss = ((model(_pairs(theta, x))[:, 0] - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def _pairs(theta, x):
    return torch.tensor(np.column_stack([theta, x]), dtype=torch.float32)


torch.set_num_threads(1)
for trained, seeds in [(True, 12), (False, 16)]:
    for seed in range(seeds):
        width = [32, 64, 128, 256][seed % 4]
        model = network(seed, width, trained)
        rng = np.random.default_rng(100 + seed)
        theta = rng.uniform(1, 9, 2000)
        x = rng.poisson(theta)
        # pairs drawn together, and each θ with the count of another pair
        pairs = torch.cat([_pairs(theta, x), _pairs(theta, rng.permutation(x))])
        with torch.no_grad():
            batch = model(pairs)[:, 0].double().numpy()
            single = np.array([model(pair[None]).item() for pair in pairs])
        typical = np.median(np.unique(np.abs(batch[:2000])))
        change = np.abs(batch - single) / np.maximum(np.abs(batch), typical) / UNIT
        print(f"trained={trained} width={width} largest change {change.max():.1f} units")
