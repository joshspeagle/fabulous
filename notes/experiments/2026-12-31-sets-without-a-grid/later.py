"""Later tests of draws on harder sets, added after the protocol was finished (#106).

    python later.py > later.out  # about four minutes on one core

Four questions, on seeds of their own. What do 20,000 draws give on strongly curved sets, and what
do a stop at a target error and one redraw in a larger ellipsoid change? What does a calibrator
say beyond a bound of the parameters? What is reported when the start is far from the set? How
many calls does each step cost?
"""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import cases
import numpy as np
import sets
from scipy import stats

import fabulous as fab

SEED = 1_062  # apart from the 106 of the experiment and the 1,061 of a pilot run
REPLICATES = 150
EDGE_REPLICATES = 2_000
FIXED = 20_000  # proposals of the plain rule, as first recommended
TARGET = 0.02  # the relative standard error of a volume at which the other rule stops
LIMIT = 125_000  # its calls, with the start and the search, as in the protocol
BATCH = 5_000
FITS, PAIRS = 10, 20_000


def radius(p: int) -> float:
    """The radius of the exact 90% set of x ~ N(θ, I) with the distance as statistic."""
    return math.sqrt(stats.chi2.ppf(cases.LEVEL, p))


def ball_volume(p: int) -> float:
    """The volume of that set."""
    return math.exp(sets.log_ball(p)) * radius(p) ** p


class Banana:
    """x ~ N(y, I), where θ is y with y₂, y₄, … replaced by width·y₂ + bend·y₁², and so on.

    The map has a constant Jacobian, so the volume is exact. Coordinates pair up, and the last
    one stays as it is for odd p. The posterior is N(x, I) in y, mapped.
    """

    def __init__(self, p: int, bend: float, width: float = 1.0):
        self.p, self.bend, self.width = p, bend, width
        self.first = np.arange(0, p - 1, 2)

    def forward(self, y: sets.Floats) -> sets.Floats:
        theta = y.copy()
        theta[:, self.first + 1] *= self.width
        theta[:, self.first + 1] += self.bend * y[:, self.first] ** 2
        return theta

    def backward(self, theta: sets.Floats) -> sets.Floats:
        y = theta.copy()
        y[:, self.first + 1] -= self.bend * theta[:, self.first] ** 2
        y[:, self.first + 1] /= self.width
        return y

    def problem(self, rng: np.random.Generator) -> cases.Problem:
        r, x = radius(self.p), rng.standard_normal(self.p)

        def member(theta: sets.Floats) -> sets.Bools:
            return np.square(self.backward(theta) - x).sum(axis=1) <= r**2

        interval = np.column_stack([x - r, x + r])
        # a bent axis has its extremes on the circle, since width·y₂ has no stationary point
        angle = np.linspace(0, 2 * math.pi, 20_001)
        for i in self.first:
            bent = self.bend * (x[i] + r * np.cos(angle)) ** 2
            bent += self.width * (x[i + 1] + r * np.sin(angle))
            interval[i + 1] = bent.min(), bent.max()
        volume = ball_volume(self.p) * self.width ** len(self.first)
        posterior = self.forward(x + rng.standard_normal((2_000, self.p)))
        return cases.Problem(x, member, posterior, volume, interval)

    def sample(self, x: sets.Floats, n: int, rng: np.random.Generator) -> sets.Floats:
        """n points uniform on the set of x, shape (n, p)."""
        return self.forward(x + radius(self.p) * sets.in_ball(n, self.p, rng))


def truncated(x: sets.Floats, n: int, rng: np.random.Generator) -> sets.Floats:
    """n draws of N(x, I) in θ ≥ 0, shape (n, p)."""
    return stats.truncnorm.rvs(-x, np.inf, loc=x, size=(n, len(x)), random_state=rng)


class Bounded:
    """x ~ N(θ, I) with θ ≥ 0, seen at one x: a ball with what lies beyond the bounds cut off."""

    x = np.array([0.3, 0.3, 3.0])
    p = 3

    def __init__(self) -> None:
        rng = np.random.default_rng([SEED, 0])
        points = self.x + radius(self.p) * sets.in_ball(4_000_000, self.p, rng)
        inside = (points >= 0).all(axis=1)
        self.points, self.volume = points[inside], ball_volume(self.p) * float(inside.mean())

    def problem(self, rng: np.random.Generator) -> cases.Problem:
        r = radius(self.p)

        def member(theta: sets.Floats) -> sets.Bools:
            return (np.square(theta - self.x).sum(axis=1) <= r**2) & (theta >= 0).all(axis=1)

        interval = np.column_stack([np.maximum(self.x - r, 0), self.x + r])
        return cases.Problem(self.x, member, truncated(self.x, 2_000, rng), self.volume, interval)

    def sample(self, x: sets.Floats, n: int, rng: np.random.Generator) -> sets.Floats:
        """n points uniform on the set, shape (n, p)."""
        return self.points[rng.integers(len(self.points), size=n)]


@dataclass
class Answer:
    """What a rule says of a set, with the relative standard error that it would return."""

    shape: sets.Ellipsoid
    volume: float
    error: float
    share: float  # of the ellipsoid that the set fills
    inside: sets.Floats
    edge: bool  # members in the outer 1% of the last ellipsoid
    enlarged: bool = False


def answer(shape: sets.Ellipsoid, theta: sets.Floats, kept: sets.Bools) -> Answer:
    """The volume and its binomial error from uniform draws in the ellipsoid."""
    share, inside = float(kept.mean()), theta[kept]
    error = math.sqrt((1 - share) / len(inside)) if len(inside) else math.inf
    outer = np.linalg.norm(shape.white(inside), axis=1) > 0.99 * shape.radius
    volume = math.exp(shape.log_volume) * share
    return Answer(shape, volume, error, share, inside, bool(outer.any()))


def propose(
    member: sets.Member, shape: sets.Ellipsoid, n: int, rng: np.random.Generator
) -> tuple[sets.Floats, sets.Bools]:
    """n uniform draws in the ellipsoid and their membership."""
    theta = shape.theta(sets.in_ball(n, len(shape.center), rng) * shape.radius)
    return theta, member(theta)


def larger(shape: sets.Ellipsoid) -> sets.Ellipsoid:
    """The ellipsoid with a radius 10% larger."""
    return sets.Ellipsoid(shape.center, shape.factor, sets.MARGIN * shape.radius)


def cut_off(shape: sets.Ellipsoid, uniform: sets.Floats) -> float:
    """The share of the set beyond the ellipsoid, from points uniform on the set."""
    return float((np.linalg.norm(shape.white(uniform), axis=1) > shape.radius).mean())


def until(member: sets.Member, shape: sets.Ellipsoid, rng: np.random.Generator) -> Answer:
    """Draw in batches until the error is at most `TARGET` or the calls reach `LIMIT`.

    The first member at the edge makes the radius 10% larger and starts the draws again, once,
    and only while half of the calls are left. After that the edge is reported.
    """
    room = LIMIT - sets.extremes_calls(len(shape.center))
    enlarged = False
    theta, kept = np.empty((0, len(shape.center))), np.empty(0, bool)
    while True:
        more = propose(member, shape, min(BATCH, room - member.calls), rng)
        theta, kept = np.concatenate([theta, more[0]]), np.concatenate([kept, more[1]])
        found = answer(shape, theta, kept)
        if found.edge and not enlarged and member.calls <= room / 2:
            shape = larger(shape)
            enlarged, theta, kept = True, theta[:0], kept[:0]
        elif found.error <= TARGET or member.calls >= room:
            found.enlarged = enlarged
            return found


def rms(values: sets.Floats) -> str:
    """The root mean square with its standard error."""
    square = values**2
    root = math.sqrt(square.mean())
    return f"{root:.4f} ± {square.std(ddof=1) / (2 * root * math.sqrt(len(values))):.4f}"


def mean(values: sets.Floats) -> str:
    """The mean with its standard error."""
    return f"{values.mean():.4f} ± {values.std(ddof=1) / math.sqrt(len(values)):.4f}"


def compare(name: str, number: int, case: Banana | Bounded) -> None:
    """Print the errors of 20,000 draws, of `until` and of rays over the replicates of a case."""
    rows: dict[str, list[tuple[float, ...]]] = {"fixed": [], "until": []}
    slanted = []
    for i in range(REPLICATES):
        problem = case.problem(np.random.default_rng([SEED, number, i, 0]))
        length = np.ptp(problem.interval, axis=1)[:, None]
        uniform = case.sample(problem.theta, 20_000, np.random.default_rng([SEED, number, i, 1]))
        for rule, lines in rows.items():
            rng = np.random.default_rng([SEED, number, i, 2])  # the same ellipsoid for both
            member = sets.Member(problem.member)
            shape, pool = sets.locate(member, problem.posterior, rng)
            assert shape is not None
            if rule == "until":
                said = until(member, shape, rng)
            else:
                said = answer(shape, *propose(member, shape, FIXED, rng))
                star = sets.rays(sets.Member(problem.member), shape, pool, FIXED, rng)
                slanted.append((star.volume / problem.volume - 1, star.flags["star"] > 0))
            ends = np.full_like(problem.interval, np.nan)
            if len(said.inside):
                ends = sets.extremes(member, said.inside, rng)
            short = (ends - problem.interval) * [1, -1] / length
            error = said.volume / problem.volume - 1
            flags = (len(said.inside) < 100, said.edge, said.enlarged)
            costs = (said.share, member.calls)
            lines.append(
                (
                    error,
                    said.error,
                    cut_off(said.shape, uniform),
                    short.mean(),
                    short.max(),
                    *flags,
                    *costs,
                )
            )
    for rule, lines in rows.items():
        table = np.array(lines, float).T
        error, returned, cut, short, worst, few, edge, enlarged, share, calls = table
        far = np.abs(error) > 0.1
        print(
            f"{name:14s} {rule} | {rms(error)}, mean {mean(error)} | {np.median(returned):.4f}, "
            f"max {returned.max():.3f}, met {np.mean(returned <= TARGET):.2f}, beyond two "
            f"{np.mean(np.abs(error) > 2 * returned):.3f} | {far.sum()}, flagged "
            f"{np.sum(far & (few + edge > 0))}, returned > 5% {np.sum(far & (returned > 0.05))} | "
            f"{cut.mean():.5f}, max {cut.max():.4f} | few {few.mean():.3f} edge {mean(edge)} "
            f"enlarged {enlarged.mean():.2f} | {np.nanmean(short):.4f}, max "
            f"{np.nanmax(worst):.3f} | {share.mean():.4f} {calls.mean():.0f}",
            flush=True,
        )
    error, star = np.array(slanted, float).T
    far = np.abs(error) > 0.1
    print(
        f"{name:14s} rays  | {rms(error)}, mean {mean(error)} | off by > 10% {far.sum()}, "
        f"flagged {np.sum(far & (star > 0))}",
        flush=True,
    )


def learned() -> None:
    """Print the sets of calibrators at the x of `Bounded`, without and with the bounds."""
    case = Bounded()
    model = fab.examples.GaussianMean(case.p, prior_scale=100.0)
    statistic = fab.Waldo.from_moments(model.posterior.mean, model.posterior.cov)
    rows: dict[str, list[tuple[float, ...]]] = {"plain": [], "with bounds": []}
    for fit in range(FITS):
        rng = np.random.default_rng([SEED, 1, fit])
        theta = rng.uniform(0, 6, (PAIRS, case.p))
        calibrator = fab.Calibrator(statistic, levels=cases.LEVEL, random_state=fit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)
            calibrator.fit(theta, theta + rng.standard_normal(theta.shape))

        def plain(theta: sets.Floats, calibrator: fab.Calibrator = calibrator) -> sets.Bools:
            x = np.repeat(case.x[None], len(theta), axis=0)
            return np.asarray(calibrator.contains(theta, x, cases.LEVEL))

        def supported(theta: sets.Floats, plain: Callable[..., sets.Bools] = plain) -> sets.Bools:
            answer = (theta >= 0).all(axis=1)
            if answer.any():
                answer[answer] = plain(theta[answer])
            return answer

        posterior = truncated(case.x, 2_000, rng)
        for rule, function in (("plain", plain), ("with bounds", supported)):
            member = sets.Member(function)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                shape, _ = sets.locate(member, posterior, rng)
                assert shape is not None
                said = until(member, shape, rng)
            outside = float((said.inside < 0).any(axis=1).mean())
            extrapolated = any(issubclass(one.category, fab.CalibrationWarning) for one in caught)
            rows[rule].append((said.volume, outside, said.edge, extrapolated))
    print(f"exact volume with the bounds {case.volume:.2f}, without {ball_volume(case.p):.2f}")
    for rule, lines in rows.items():
        volume, outside, edge, warned = np.array(lines, float).T
        print(
            f"{rule}: volume {mean(volume)}, share beyond a bound {mean(outside)}, edge flag in "
            f"{edge.sum():.0f} and CalibrationWarning in {warned.sum():.0f} of {FITS} fits"
        )


def edges(number: int, case: Banana, name: str) -> None:
    """Print how often 20,000 draws raise the edge flag, before and after one redraw."""
    before, after, cut = [], [], []
    for i in range(EDGE_REPLICATES):
        rng = np.random.default_rng([SEED, number, i])
        problem = case.problem(rng)
        member = sets.Member(problem.member)
        shape, _ = sets.locate(member, problem.posterior, rng)
        assert shape is not None
        said = answer(shape, *propose(member, shape, FIXED, rng))
        before.append(said.edge)
        cut.append(cut_off(shape, case.sample(problem.theta, 20_000, rng)))
        if said.edge:
            shape = larger(shape)
            said = answer(shape, *propose(member, shape, FIXED, rng))
        after.append(said.edge)
    print(
        f"{name}: {mean(np.array(before, float))}, after one redraw {mean(np.array(after, float))}"
        f", largest share cut off before it {max(cut):.4f}",
        flush=True,
    )


def misplaced(number: int, distance: float, scale: float) -> None:
    """Print what becomes of a set at p = 5 when the start lies away from it."""
    r, rows = radius(5), []
    for i in range(REPLICATES):
        rng = np.random.default_rng([SEED, number, i])
        member = sets.Member(lambda theta: np.square(theta).sum(axis=1) <= r**2)
        start = distance * np.eye(5)[0] + scale * rng.standard_normal((2_000, 5))
        shape, _ = sets.locate(member, start, rng)
        if shape is not None:
            said = until(member, shape, rng)
            cut = cut_off(said.shape, r * sets.in_ball(20_000, 5, rng))
            rows.append((abs(said.volume / ball_volume(5) - 1), said.error, cut, said.edge))
    error, returned, cut, edge = np.array(rows, float).T
    far = error > 0.1
    print(
        f"start {distance:.0f} away, scale {scale}: not found {REPLICATES - len(rows)} of "
        f"{REPLICATES} | found: largest volume error {error.max():.3f}, largest share cut off "
        f"{cut.max():.3f} | off by > 10% {far.sum()}, returned > 5% "
        f"{np.sum(far & (returned > 0.05))}, edge flag {np.sum(far & (edge > 0))}",
        flush=True,
    )


def costs() -> None:
    """Print the calls of each step on the protocol's `matched-5` and `matched-3`."""
    for p in (3, 5):
        case, calls = cases.CASES[f"matched-{p}"](), []
        for i in range(REPLICATES):
            rng = np.random.default_rng([SEED, 2, p, i])
            problem = case.problem(rng, 2_000)
            member = sets.Member(problem.member)
            shape, _ = sets.locate(member, problem.posterior, rng)
            assert shape is not None
            start = member.calls
            fixed = answer(shape, *propose(member, shape, FIXED, rng))
            spent = member.calls
            sets.extremes(member, fixed.inside, rng)
            search, counted = member.calls - spent, sets.Member(problem.member)
            shape, _ = sets.locate(counted, problem.posterior, rng)
            assert shape is not None
            said = until(counted, shape, rng)
            total = counted.calls + search
            calls.append((start, FIXED, search, member.calls, fixed.share, total, said.error))
        means = np.mean(calls, axis=0)
        print(
            "matched-{}: start {:.0f}, draws {:.0f}, search {:.0f}, together {:.0f}, share kept "
            "{:.3f} | until: {:.0f} calls, error {:.4f}".format(p, *means)
        )


def main() -> None:
    """Run every test."""
    print("CALLS")
    costs()
    print("\nBOUNDED PARAMETERS, x = (0.3, 0.3, 3) with θ ≥ 0, learned critical values")
    learned()
    print(f"\nCURVED AND BOUNDED SETS, exact, {REPLICATES} replicates")
    print(
        "case, rule | volume error: rms, mean | returned error: median, max, share at most "
        f"{TARGET}, share of errors beyond two returned | off by > 10% | cut off by the ellipsoid "
        "| shares flagged few and edge, and enlarged | ends short, in lengths: mean, largest "
        "| share of the ellipsoid kept, calls"
    )
    shapes = {"mild": (0.5, 1.0), "medium": (1.5, 1.0), "strong": (4.0, 1.0), "thin": (1.5, 0.2)}
    number = 10
    for p in (3, 4, 5):
        for name, (bend, width) in shapes.items():
            compare(f"{name}, p = {p}", number, Banana(p, bend, width))
            number += 1
    compare("bounded, p = 3", number, Bounded())
    print(f"\nEDGE FLAGS of 20,000 draws, {EDGE_REPLICATES} replicates")
    for p in (3, 4, 5):
        number += 1
        edges(number, Banana(p, *shapes["mild"]), f"mild, p = {p}")
    print("\nA START AWAY FROM THE SET, p = 5")
    for place in ((6.0, 0.5), (8.0, 0.5), (10.0, 0.3), (10.0, 1.0)):
        number += 1
        misplaced(number, *place)


if __name__ == "__main__":
    main()
