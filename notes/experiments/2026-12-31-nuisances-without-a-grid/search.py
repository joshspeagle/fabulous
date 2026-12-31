"""Ways to find the largest value of a learned function over ν, for many θ at once.

Each takes a function of ν (T, m, q) in the unit box, whose values (T, m) belong to T separate
problems (one per θ, or per pair of an observation and θ), and spends the same number of
evaluations on each problem. It returns the largest value found (T,) and its ν (T, q).
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.stats import qmc

Floats = NDArray[np.float64]
Objective = Callable[[Floats], Floats]
Found = tuple[Floats, Floats]


class Counted:
    """An objective that counts its evaluations per problem."""

    def __init__(self, function: Objective, problems: int, q: int):
        self.function, self.problems, self.q, self.calls = function, problems, q, 0

    def __call__(self, nu: Floats) -> Floats:
        self.calls += nu.shape[1]
        return self.function(nu)

    def shared(self, points: Floats) -> tuple[Floats, Floats]:
        """The same points (m, q) for every problem: ν (T, m, q) and values (T, m)."""
        nu = np.broadcast_to(points, (self.problems, *points.shape))
        return nu, self(nu)


def regular(k: int, q: int) -> Floats:
    """A regular grid of k points per axis with the ends of the box, (k^q, q)."""
    axes = np.meshgrid(*[np.linspace(0, 1, k)] * q, indexing="ij")
    return np.stack(axes, axis=-1).reshape(-1, q)


def sobol(n: int, q: int, rng: np.random.Generator, stretch: float = 0.0) -> Floats:
    """n scrambled Sobol points. Points of a box wider by ``stretch`` are clipped to its faces."""
    bits = int(np.ceil(np.log2(max(n, 2))))
    points = qmc.Sobol(q, rng=rng).random_base2(bits)[:n]
    return np.clip((1 + 2 * stretch) * points - stretch, 0, 1)


def _take(nu: Floats, values: Floats, count: int) -> tuple[Floats, Floats]:
    # the largest values of each problem in decreasing order, (T, count), and their ν
    order = np.argsort(-values, axis=1, kind="stable")[:, :count]
    return np.take_along_axis(nu, order[..., None], axis=1), np.take_along_axis(values, order, 1)


def _best(nu: Floats, values: Floats) -> Found:
    nu, values = _take(nu, values, 1)
    return values[:, 0], nu[:, 0]


def largest(f: Counted, points: Floats) -> Found:
    """The largest value over fixed points, shared by every problem."""
    return _best(*f.shared(points))


def poll(
    f: Counted,
    points: Floats,
    budget: int,
    rng: np.random.Generator,
    *,
    starts: int,
    half: float,
) -> Found:
    """Steps of ±h along q random orthogonal directions from the best of the given points.

    A start moves to its best trial if that is larger, and halves its h otherwise.
    """
    nu, values = _take(*f.shared(points), starts)
    shape = (f.problems, starts)
    h = np.full(shape, half)
    t, s = np.arange(f.problems)[:, None], np.arange(starts)
    while f.calls + 2 * f.q * starts <= budget:
        axes = np.linalg.qr(rng.standard_normal((*shape, f.q, f.q)))[0]
        step = np.concatenate([axes, -axes], axis=2) * h[..., None, None]
        proposal = np.clip(nu[:, :, None] + step, 0, 1)
        found = f(proposal.reshape(f.problems, -1, f.q)).reshape(*shape, 2 * f.q)
        at = found.argmax(axis=2)
        top = np.take_along_axis(found, at[..., None], 2)[..., 0]
        better = top > values
        nu = np.where(better[..., None], proposal[t, s, at], nu)
        values = np.where(better, top, values)
        h = np.where(better, h, h / 2)
    return _best(nu, values)


def climb(
    f: Counted, slope: Objective, points: Floats, steps: int, *, starts: int, half: float
) -> Found:
    """Steps of length h along the gradient from the best points, clipped to the box.

    ``slope`` gives a direction of increase (T, m, q) at ν (T, m, q). Each step costs one value and
    one gradient per start. A start moves if its value rises, and halves its h otherwise.
    """
    nu, values = _take(*f.shared(points), starts)
    h = np.full(values.shape, half)
    direction = slope(nu)
    for _ in range(steps):
        # without the components that point out of the box
        out = (nu <= 0) & (direction < 0) | (nu >= 1) & (direction > 0)
        inward = np.where(out, 0, direction)
        norm = np.linalg.norm(inward, axis=-1, keepdims=True)
        proposal = np.clip(nu + h[..., None] * inward / np.where(norm > 0, norm, 1), 0, 1)
        found, turned = f(proposal), slope(proposal)
        better = found > values
        nu = np.where(better[..., None], proposal, nu)
        direction = np.where(better[..., None], turned, direction)
        values = np.where(better, found, values)
        h = np.where(better, h, h / 2)
    return _best(nu, values)
