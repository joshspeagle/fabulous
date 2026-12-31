"""Descriptions of a confidence set in p dimensions that call only its membership (#106).

A set is given as ``member(theta) -> bool (n,)``, and the posterior as draws. Nothing else about
the problem enters. `locate` finds an ellipsoid around the set. `draws`, `rays` and `tree`
describe the set inside it, and `extremes` sharpens the marginal intervals of any of them.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

MARGIN = 1.1  # the ellipsoid's radius over that of the farthest member seen
PILOT = 2_000  # draws in each round of `locate`
VERIFY = 4_000  # draws of its last round


class Member:
    """Membership with a count of its calls, each one statistic and one critical value."""

    def __init__(self, function: Callable[[Floats], Bools]):
        self.function, self.calls = function, 0

    def __call__(self, theta: Floats) -> Bools:
        self.calls += len(theta)
        return self.function(theta)


@dataclass
class Ellipsoid:
    """The θ = center + factor z with ‖z‖ ≤ radius, factor lower triangular, shape (p, p)."""

    center: Floats
    factor: Floats
    radius: float

    def theta(self, z: Floats) -> Floats:
        return self.center + z @ self.factor.T

    def white(self, theta: Floats) -> Floats:
        return np.linalg.solve(self.factor, (theta - self.center).T).T

    @property
    def log_volume(self) -> float:
        p = len(self.center)
        return log_ball(p) + p * math.log(self.radius) + np.log(np.diag(self.factor)).sum()


@dataclass
class Description:
    """What one method says of one set."""

    volume: float
    inside: Floats  # members, shape (s, p), from which the intervals are read
    interval: Floats  # shape (p, 2)
    stored: Callable[[Floats], bool]  # membership of one θ from what is stored, without a call
    reach: Callable[[Floats], bool]  # the same with calls: whether the description holds θ
    flags: dict[str, float] = field(default_factory=dict)  # the method's checks of itself


def log_ball(p: int) -> float:
    """The log volume of the unit ball in p dimensions."""
    return 0.5 * p * math.log(math.pi) - math.lgamma(0.5 * p + 1)


def directions(n: int, p: int, rng: np.random.Generator) -> Floats:
    """n unit vectors in opposite pairs, uniform on the sphere, shape (n, p)."""
    if p == 1:
        return np.array([[1.0], [-1.0]])
    half = rng.standard_normal((n // 2, p))
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    return np.concatenate([half, -half])


def in_ball(n: int, p: int, rng: np.random.Generator) -> Floats:
    """n points uniform in the unit ball, shape (n, p)."""
    z = rng.standard_normal((n, p))
    return z * (rng.random(n) ** (1 / p) / np.linalg.norm(z, axis=1))[:, None]


def _fit(points: Floats) -> tuple[Floats, Floats]:
    p = points.shape[1]
    cov = np.atleast_2d(np.cov(points, rowvar=False))
    return points.mean(axis=0), np.linalg.cholesky(cov + 1e-12 * np.trace(cov) / p * np.eye(p))


def _around(center: Floats, factor: Floats, points: Floats, margin: float) -> Ellipsoid:
    shape = Ellipsoid(center, factor, 1.0)
    shape.radius = margin * float(np.linalg.norm(shape.white(points), axis=1).max())
    return shape


def locate(
    member: Member, posterior: Floats, rng: np.random.Generator, rounds: int = 12
) -> tuple[Ellipsoid | None, Floats]:
    """An ellipsoid that holds the set, and the members found, or None if none was found.

    It starts at 1.5 times the reach of the posterior draws and samples uniformly. While members
    lie in its outer 5% it grows. Otherwise it is fitted to the members, with a margin of 10%.
    """
    p = posterior.shape[1]
    shape = _around(*_fit(posterior), posterior, 1.5)
    pool = posterior[member(posterior)]
    for _ in range(rounds):
        z = in_ball(PILOT, p, rng) * shape.radius
        theta = shape.theta(z)
        accepted = member(theta)
        kept = theta[accepted]
        pool = np.concatenate([pool, kept])
        if not len(pool):
            shape.radius *= 1.5
            continue
        if (np.linalg.norm(z[accepted], axis=1) > 0.95 * shape.radius).any():
            shape.radius *= 1.5
            continue
        source = kept if len(kept) >= 10 * p else pool
        if len(source) < 2 * p + 1:
            continue
        fitted = _around(*_fit(source), pool, MARGIN)
        done = len(kept) >= 10 * p and fitted.log_volume > shape.log_volume - 0.3
        if fitted.log_volume < shape.log_volume:
            shape = fitted
        if done:
            break
    if len(pool) < 2 * p + 1:
        return None, pool
    for _ in range(4):
        z = in_ball(VERIFY, p, rng) * shape.radius
        theta = shape.theta(z)
        accepted = member(theta)
        pool = np.concatenate([pool, theta[accepted]])
        if not (np.linalg.norm(z[accepted], axis=1) > 0.95 * shape.radius).any():
            break
        shape.radius *= MARGIN
    return shape, pool


def _range(points: Floats) -> Floats:
    return np.column_stack([points.min(axis=0), points.max(axis=0)])


def draws(member: Member, shape: Ellipsoid, n: int, rng: np.random.Generator) -> Description:
    """Uniform draws in the ellipsoid, kept when they lie in the set."""
    p = len(shape.center)
    z = in_ball(n, p, rng) * shape.radius
    theta = shape.theta(z)
    accepted = member(theta)
    outer = np.linalg.norm(z[accepted], axis=1) > 0.99 * shape.radius

    def reach(point: Floats) -> bool:
        return bool(
            np.linalg.norm(shape.white(point[None])) <= shape.radius and member(point[None])[0]
        )

    def stored(point: Floats) -> bool:
        # the answer of the nearest of all draws, kept or not
        white = shape.white(point[None])
        if np.linalg.norm(white) > shape.radius:
            return False
        return bool(accepted[np.square(z - white).sum(axis=1).argmin()])

    volume = float(np.exp(shape.log_volume) * accepted.mean())
    inside = theta[accepted]
    interval = _range(inside) if len(inside) else np.full((p, 2), np.nan)
    flags = {"edge": float(outer.sum()), "few": float(accepted.sum() < 100)}
    return Description(volume, inside, interval, stored, reach, flags)


STEPS = 12  # bisections of a ray
PROBES = 6  # checks of a ray, half on each side of its boundary


def _radii(
    member: Member, shape: Ellipsoid, origin: Floats, u: Floats
) -> tuple[Floats, Floats, Bools]:
    # the largest radius known inside along each ray z = origin + r u, the outermost one tried,
    # and whether that one was still inside
    along = u @ origin
    outer = -along + np.sqrt(along**2 + shape.radius**2 - origin @ origin)
    open_ = member(shape.theta(origin + outer[:, None] * u))
    for _ in range(3):
        if not open_.any():
            break
        outer[open_] *= 2
        open_[open_] = member(shape.theta(origin + outer[open_, None] * u[open_]))
    low, high = np.zeros(len(u)), outer.copy()
    for _ in range(STEPS):
        middle = 0.5 * (low + high)
        inside = member(shape.theta(origin + middle[:, None] * u))
        low, high = np.where(inside, middle, low), np.where(inside, high, middle)
    return low, outer, open_


def rays(
    member: Member, shape: Ellipsoid, pool: Floats, n: int, rng: np.random.Generator
) -> Description:
    """Radii to the boundary from a member near the set's mean, for about n calls."""
    p = len(shape.center)
    white = shape.white(pool)
    mean = white[-min(len(white), VERIFY) :].mean(axis=0)
    central = white[np.square(white - mean).sum(axis=1).argmin()]
    origin = mean if member(shape.theta(mean[None]))[0] else central
    count = 2 * max(1, n // (2 * (STEPS + 1 + PROBES)))
    u = directions(count, p, rng)
    radii, outer, open_ = _radii(member, shape, origin, u)

    # a star-shaped set holds every point below the radius and none above it
    t = rng.random((PROBES, len(u)))
    split = PROBES // 2
    t[:split] *= radii
    gap = 2 * outer / 2**STEPS
    t[split:] = radii + gap + t[split:] * np.maximum(outer - radii - gap, 0)
    probed = member(shape.theta((origin + t[..., None] * u).reshape(-1, p))).reshape(t.shape)
    wrong = (~probed[:split]).any(axis=0) | (probed[split:] & (t[split:] <= outer)).any(axis=0)

    def reach(point: Floats) -> bool:
        step = shape.white(point[None])[0] - origin
        r = np.linalg.norm(step)
        if r == 0:
            return True
        return bool(r <= _radii(member, shape, origin, step[None] / r)[0][0] + gap.max())

    def stored(point: Floats) -> bool:
        # the radius interpolated from the 2p nearest rays, weighted by inverse distance
        step = shape.white(point[None])[0] - origin
        r = np.linalg.norm(step)
        if r == 0:
            return True
        distance = np.linalg.norm(u - step / r, axis=1)
        near = np.argsort(distance)[: 1 if p == 1 else 2 * p]
        weight = 1 / np.maximum(distance[near], 1e-12)
        return bool(r <= weight @ radii[near] / weight.sum())

    middle = radii + 0.5 * outer / 2**STEPS
    volume = float(np.exp(log_ball(p)) * np.diag(shape.factor).prod() * np.mean(middle**p))
    inside = shape.theta(origin + radii[:, None] * u)
    flags = {"edge": float(open_.sum()), "star": float(wrong.mean())}
    return Description(volume, inside, _range(inside), stored, reach, flags)


@dataclass
class _Level:
    # the cells of one level: integer coordinates, sorted keys, membership of their centers,
    # and whether each was split
    size: int
    cells: NDArray[np.int64]
    keys: NDArray[np.int64]
    inside: Bools
    split: Bools


def _keys(cells: NDArray[np.int64], size: int) -> NDArray[np.int64]:
    return cells @ (size ** np.arange(cells.shape[1], dtype=np.int64))


def _lookup(levels: list[_Level], cells: NDArray[np.int64]) -> Bools:
    # membership of cells of the last level, read from the finest cell that holds each
    answer, found = np.zeros(len(cells), bool), np.zeros(len(cells), bool)
    for depth, level in enumerate(reversed(levels)):
        rows = np.flatnonzero(~found)
        keys = _keys(cells[rows] >> depth, level.size)
        at = np.minimum(np.searchsorted(level.keys, keys), len(level.keys) - 1)
        hit = level.keys[at] == keys
        answer[rows[hit]], found[rows[hit]] = level.inside[at[hit]], True
    return answer


def tree(
    member: Member, shape: Ellipsoid, n: int, rng: np.random.Generator, *, refine: bool = True
) -> Description:
    """Cells split where the membership of their centers changes, for about n calls.

    With ``refine=False`` it is one regular grid of n cells, the baseline.
    """
    p = len(shape.center)
    size = int((n / 8 if refine else n) ** (1 / p) + 1e-9)
    size = max(2, min(size, 16) if refine else size)
    width = 2 * shape.radius

    def centers(cells: NDArray[np.int64], size: int) -> Floats:
        return shape.theta(((cells + 0.5) / size - 0.5) * width)

    def level(cells: NDArray[np.int64], size: int) -> _Level:
        keys = _keys(cells, size)
        order = np.argsort(keys)
        cells = cells[order]
        inside = member(centers(cells, size))
        return _Level(size, cells, keys[order], inside, np.zeros(len(cells), bool))

    axes = np.indices((size,) * p, dtype=np.int64).reshape(p, -1).T
    levels, spent = [level(axes, size)], len(axes)
    corners = np.indices((2,) * p, dtype=np.int64).reshape(p, -1).T
    while refine and levels[-1].size < 10_000 and (n - spent) >= 2**p:
        last = levels[-1]
        boundary = np.zeros(len(last.cells), bool)
        for axis in range(p):
            for step in (-1, 1):
                neighbor = last.cells.copy()
                neighbor[:, axis] += step
                valid = (neighbor[:, axis] >= 0) & (neighbor[:, axis] < last.size)
                rows = np.flatnonzero(valid)
                boundary[rows] |= _lookup(levels, neighbor[rows]) != last.inside[rows]
        chosen = np.flatnonzero(boundary)
        if not len(chosen):
            break
        room = (n - spent) // 2**p
        if len(chosen) > room:
            chosen = rng.choice(chosen, room, replace=False)
        last.split[chosen] = True
        children = (2 * last.cells[chosen, None] + corners).reshape(-1, p)
        levels.append(level(children, 2 * last.size))
        spent += len(children)

    volume, points, extents = 0.0, [], []
    unit = float(np.diag(shape.factor).prod())
    spread = np.abs(shape.factor).sum(axis=1)  # of a whitened unit cube on each axis of θ
    edge = 0
    for depth in levels:
        leaf = depth.inside & ~depth.split
        volume += leaf.sum() * (width / depth.size) ** p * unit
        cells = depth.cells[leaf]
        edge += int(((cells == 0) | (cells == depth.size - 1)).any(axis=1).sum())
        theta = centers(cells, depth.size)
        points.append(theta)
        half = 0.5 * width / depth.size * spread
        if len(theta):
            extents.append(np.column_stack([theta.min(axis=0) - half, theta.max(axis=0) + half]))
    if extents:
        stacked = np.stack(extents)
        interval = np.column_stack([stacked[..., 0].min(axis=0), stacked[..., 1].max(axis=0)])
    else:
        interval = np.full((p, 2), np.nan)

    def cell(point: Floats) -> NDArray[np.int64] | None:
        scaled = (shape.white(point[None]) / width + 0.5) * levels[-1].size
        cells = np.floor(scaled).astype(np.int64)
        return cells if ((cells >= 0) & (cells < levels[-1].size)).all() else None

    def stored(point: Floats) -> bool:
        cells = cell(point)
        return cells is not None and bool(_lookup(levels, cells)[0])

    def reach(point: Floats) -> bool:
        return cell(point) is not None and bool(member(point[None])[0])

    inside = np.concatenate(points)
    flags = {"edge": float(edge), "few": float(len(inside) < 100 and p > 1)}
    return Description(volume, inside, interval, stored, reach, flags)


ROUNDS = 12  # of `extremes`


def elites(p: int) -> int:
    """The members kept on each side by `extremes`."""
    return 4 * p


def extremes_calls(p: int) -> int:
    """The calls of `extremes`: 2p sides, `ROUNDS` rounds of 5 proposals for each elite."""
    return 2 * p * ROUNDS * 5 * elites(p) if p > 1 else 2 * ROUNDS * 20


def extremes(
    member: Member, inside: Floats, rng: np.random.Generator, rounds: int = ROUNDS, scale: int = 1
) -> Floats:
    """Marginal intervals from a search for the member farthest out on each side, shape (p, 2).

    Each side keeps its farthest members and proposes points with their mean and covariance,
    moved toward the mean of the farthest quarter. The proposals take the shape of the set's
    cap. The ends are members, so no interval is too long.
    """
    p = inside.shape[1]
    keep = scale * elites(p)
    offspring = 5 * keep if p > 1 else 20
    sides = np.concatenate([-np.eye(p), np.eye(p)])  # (2p, p)
    score = inside @ sides.T
    best = np.stack([inside[np.argsort(-column)[:keep]] for column in score.T])  # (2p, e, p)
    count = best.shape[1]
    if count < 3:
        return _range(inside)
    index = np.arange(2 * p)[:, None]
    for _ in range(rounds):
        mean = best.mean(axis=1, keepdims=True)
        drift = best[:, : max(1, count // 4)].mean(axis=1, keepdims=True) - mean
        weight = rng.standard_normal((2 * p, offspring, count)) / math.sqrt(count)
        weight *= rng.uniform(0, 2, (2 * p, offspring, 1))
        ahead = rng.uniform(0, 4, (2 * p, offspring, 1))
        proposal = mean + ahead * drift + np.einsum("son,snp->sop", weight, best - mean)
        accepted = member(proposal.reshape(-1, p)).reshape(2 * p, offspring)
        merged = np.concatenate([best, proposal], axis=1)
        value = np.einsum("sep,sp->se", merged, sides)
        value[:, count:][~accepted] = -np.inf
        best = merged[index, np.argsort(-value, axis=1)[:, :count]]
    ends = np.einsum("sep,sp->se", best, sides).max(axis=1)
    return np.column_stack([-ends[:p], ends[p:]])
