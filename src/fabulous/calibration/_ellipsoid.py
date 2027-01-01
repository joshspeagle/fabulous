import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from fabulous._arrays import BoolArray, FloatArray, distinct_rows

# the points drawn in each round of `_locate`, its last rounds and each round of `_draws`; the
# start uses at most the first number of draws
PILOT = 2_000
_VERIFY = 4_000
_BATCH = 5_000
_ROUNDS = 12  # of `_locate` and, at most, of `_ends`
_MARGIN = 1.1  # the ellipsoid's radius over that of the farthest member seen
_BEYOND = 1.2  # a member found this many radii out flags the set as cut (DECISIONS #106)
_OFFSPRING = 20  # proposals of each side in a round of `_ends`, times the parameters


class Description(NamedTuple):
    # a set in p dimensions, known by its membership alone; all but the last two are empty or
    # NaN when the search did not find it
    members: FloatArray  # (s, p), uniform on the set
    intervals: FloatArray  # (p, 2)
    volume: float
    error: float  # the relative standard error of the volume
    edge: bool  # whether members lie at the edge of the ellipsoid or beyond it, which cuts the set
    calls: int


class _Member:
    # membership with a count of its calls
    def __init__(self, function: Callable[[FloatArray], BoolArray]):
        self.function, self.calls = function, 0

    def __call__(self, theta: FloatArray) -> BoolArray:
        self.calls += len(theta)
        return self.function(theta)


@dataclass(frozen=True)
class _Ellipsoid:
    # the θ = center + radius · factor u with ‖u‖ ≤ 1, factor lower triangular
    center: FloatArray
    factor: FloatArray
    radius: float

    @classmethod
    def around(
        cls, points: FloatArray, margin: float, held: FloatArray | None = None
    ) -> "_Ellipsoid":
        # of the points' mean and covariance, out to margin times the farthest of them or of
        # the points held. Each parameter in units of its spread, so that the small diagonal
        # term, for points in a plane, does not depend on the units
        center, spread = points.mean(axis=0), points.std(axis=0, ddof=1)
        scaled = (points - center) / spread
        correlation = scaled.T @ scaled / (len(points) - 1) + 1e-12 * np.eye(len(center))
        factor = spread[:, None] * np.linalg.cholesky(correlation)
        shape = cls(center, factor, 1.0)
        return shape.scaled(margin * shape.reach(points if held is None else held))

    def scaled(self, by: float) -> "_Ellipsoid":
        return replace(self, radius=by * self.radius)

    def reach(self, points: FloatArray) -> float:
        # how far out the farthest of the points is, 1 at the edge, and 0 without points
        away = np.linalg.solve(self.factor, (points - self.center).T)
        return float(np.linalg.norm(away, axis=0).max(initial=0)) / self.radius

    @property
    def log_volume(self) -> float:
        p = len(self.center)
        ball = 0.5 * p * math.log(math.pi) - math.lgamma(0.5 * p + 1)
        return ball + p * math.log(self.radius) + float(np.log(np.diag(self.factor)).sum())

    def members(
        self, member: _Member, n: int, rng: np.random.Generator
    ) -> tuple[FloatArray, FloatArray]:
        # of n uniform draws, those in the set, and how far out each is, 1 at the edge
        direction = rng.standard_normal((n, len(self.center)))
        depth = rng.random(n) ** (1 / len(self.center))
        u = direction * (depth / np.linalg.norm(direction, axis=1))[:, None]
        theta = self.center + self.radius * u @ self.factor.T
        inside = member(theta)
        return theta[inside], depth[inside]


def describe(
    function: Callable[[FloatArray], BoolArray],
    start: FloatArray,
    target: float,
    max_calls: int,
    rng: np.random.Generator,
) -> Description:
    # the set {θ : function(θ)}, from uniform draws in an ellipsoid that is found from the start,
    # s > 1 points of shape (s, p) that differ in every parameter
    p, member = start.shape[1], _Member(function)
    # the search for the interval ends has at most half of the calls
    rounds = min(_ROUNDS, max_calls // 2 // _ends_calls(p))
    room = max_calls - rounds * _ends_calls(p)
    shape = _locate(member, start, room, rng)
    if shape is not None:
        shape, members, volume, error, edge = _draws(member, shape, target, room, rng)
        if len(members) >= _enough(p):
            intervals, accepted = _ends(member, members, rounds, rng)
            edge = edge or shape.reach(accepted) > _BEYOND
            return Description(members, intervals, volume, error, edge, member.calls)
    nothing = np.empty((0, p)), np.full((p, 2), np.nan)
    return Description(*nothing, math.nan, math.nan, False, member.calls)


def _enough(p: int) -> int:
    # the members, all distinct, that give an ellipsoid and the proposals of `_ends` a shape
    return 2 * p + 1


def _locate(
    member: _Member, start: FloatArray, room: int, rng: np.random.Generator
) -> _Ellipsoid | None:
    # an ellipsoid that holds the set, or None with too few members to fit one. It starts at 1.5
    # times the reach of the start. It grows while members lie in its outer 5%, and is then
    # fitted to the members. It leaves one batch of `_draws`, or less where the start alone takes
    # more of a small room
    room -= _BATCH
    shape = _Ellipsoid.around(start, 1.5)
    enough = _enough(len(shape.center))
    # resampled draws repeat rows
    pool = distinct_rows(start[member(start)])[0]
    for _ in range(_ROUNDS):
        if member.calls + PILOT > room:
            break
        kept, out = shape.members(member, PILOT, rng)
        pool = np.concatenate([pool, kept])
        if not len(pool) or (out > 0.95).any():
            shape = shape.scaled(1.5)
            continue
        many = len(kept) >= 10 * len(shape.center)
        source = kept if many else pool
        if len(source) < enough:
            continue
        fitted = _Ellipsoid.around(source, _MARGIN, held=pool)
        done = many and fitted.log_volume > shape.log_volume - 0.3
        if fitted.log_volume < shape.log_volume:
            shape = fitted
        if done:
            break
    if len(pool) < enough:
        return None
    for _ in range(4):
        if member.calls + _VERIFY > room:
            break
        if not (shape.members(member, _VERIFY, rng)[1] > 0.95).any():
            break
        shape = shape.scaled(_MARGIN)
    return shape


def _draws(
    member: _Member, shape: _Ellipsoid, target: float, room: int, rng: np.random.Generator
) -> tuple[_Ellipsoid, FloatArray, float, float, bool]:
    # the ellipsoid drawn from, the members among uniform draws, the volume, its relative
    # standard error, and whether members lie at the edge. The first member there enlarges the
    # ellipsoid and starts the draws again, once, while half of the room is left
    members: list[FloatArray] = []
    drawn, edge, enlarged = 0, False, False
    while True:
        n = min(_BATCH, room - member.calls)
        kept, out = shape.members(member, n, rng)
        members.append(kept)
        drawn, edge = drawn + n, edge or bool((out > 0.99).any())
        if edge and not enlarged and member.calls <= room / 2:
            shape = shape.scaled(_MARGIN)
            members, drawn, edge, enlarged = [], 0, False, True
            continue
        s = sum(map(len, members))
        share = s / drawn
        error = math.sqrt((1 - share) / s) if s else math.inf
        if error <= target or member.calls >= room:
            volume = math.exp(shape.log_volume) * share
            return shape, np.concatenate(members), volume, error, edge


def _ends_calls(p: int) -> int:
    # the calls of one round of `_ends`
    return 2 * p * _OFFSPRING * p


def _ends(
    member: _Member, members: FloatArray, rounds: int, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    # the range of the set in each parameter, (p, 2), and the members that the search for it
    # accepted. It looks for the member farthest out on each of the 2p sides. Each side keeps
    # its 4p farthest members and proposes points with their mean and covariance, moved toward
    # the mean of the farthest quarter of them, so the proposals take the shape of the set's
    # cap. The ends are members, so no interval is too long
    p = members.shape[1]
    offspring = _OFFSPRING * p
    sides = np.concatenate([-np.eye(p), np.eye(p)])
    best = np.stack([members[np.argsort(-score)[: 4 * p]] for score in (members @ sides.T).T])
    count = best.shape[1]
    found = [members[:0]]
    for _ in range(rounds):
        mean = best.mean(axis=1, keepdims=True)
        drift = best[:, : max(1, count // 4)].mean(axis=1, keepdims=True) - mean
        weight = rng.standard_normal((2 * p, offspring, count)) / math.sqrt(count)
        weight *= rng.uniform(0, 2, (2 * p, offspring, 1))
        ahead = rng.uniform(0, 4, (2 * p, offspring, 1))
        proposal = mean + ahead * drift + weight @ (best - mean)
        accepted = member(proposal.reshape(-1, p)).reshape(2 * p, offspring)
        found.append(proposal[accepted])
        candidates = np.concatenate([best, proposal], axis=1)
        score = np.einsum("sep,sp->se", candidates, sides)
        score[:, count:][~accepted] = -np.inf
        order = np.argsort(-score, axis=1)[:, :count]
        best = np.take_along_axis(candidates, order[:, :, None], axis=1)
    ends = np.einsum("sep,sp->se", best, sides).max(axis=1)
    return np.column_stack([-ends[:p], ends[p:]]), np.concatenate(found)
