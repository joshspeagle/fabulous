"""Find the ends and the boundary of learned sets with and without gradients (#111).

    python trace.py --pilot     # observations of the pilot seeds, for errors and times
    python trace.py > trace.out
    python trace.py 3           # one of the four cases

A set is {θ : f(θ) ≤ 0} with f(θ) = λ(x; θ) − ĉ(θ), where ĉ comes from `NeuralQuantile` in a
`Calibrator`. The ends of its marginal intervals and its radii along rays are found from
values of f through the package's public methods, and from f and ∇f through PyTorch.
"""

import argparse
import inspect
import itertools
import pathlib
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import zuko
from numpy.typing import NDArray
from scipy import optimize

import fabulous as fab

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "2026-12-31-sets-without-a-grid"))
import sets  # the search of the experiment on sets without a grid

Floats = NDArray[np.float64]
LEVEL, PAIRS, DRAWS, OBSERVATIONS = 0.9, 50_000, 2_000, 20
SHORT, TAIL = 0.001, 0.01  # equal accuracy: the mean shortfall of an end, and its tail
RADIUS = 0.001  # equal accuracy of a radius, relative to it
SLOPES = ("differences", "PyTorch, exact", "PyTorch, smooth")
CROSSINGS = ("bisection", "secant", "Newton, exact", "Newton, smooth")
STEP = 0.01  # of the finite differences, in standard deviations of the start's draws
RAYS = 64
ROUNDS = ((3, 1), (4, 1), (6, 1), (8, 1), (12, 1), (12, 2), (12, 4))  # rounds, scale of the search
ITERATIONS = (2, 3, 4, 5, 6, 8, 12, 16)  # of SLSQP
WINDOW = 250  # statistics on each side over which the slope of the normal-score map is averaged
POINTS = (25, 50, 100, 200, 400, 800)  # of the grid per axis, p = 2 only


@dataclass
class Case:
    """A model, its statistic, and draws around θ̂(x) from which every method starts."""

    name: str
    p: int
    propose: Callable[[int, np.random.Generator], Floats]  # calibration θ
    truths: Callable[[int, np.random.Generator], Floats]  # θ of the observations
    simulate: Callable[[Floats, np.random.Generator], Floats]
    statistic: fab.Statistic
    tensor: Callable[[Any, Any], Any]  # the same statistic on tensors θ (n, p) and x (n, p)
    start: Callable[[Floats, np.random.Generator], Floats]  # draws for one x (1, p)


def gaussian(p: int) -> Case:
    """x ~ N(θ, I) with the exact Waldo statistic."""
    model = fab.examples.GaussianMean(p)
    k, v = model.shrinkage, model.variance

    def waldo(theta: Any, x: Any) -> Any:
        return ((k * x - theta) ** 2).sum(1) / v

    return Case(
        f"gaussian-{p}",
        p,
        lambda n, rng: rng.normal(0, 3, (n, p)),
        lambda n, rng: model.prior.sample(n, rng=rng),
        lambda theta, rng: model.simulate(theta, rng=rng),
        fab.Statistic(waldo),
        waldo,
        lambda x, rng: model.posterior.sample(DRAWS, x, rng=rng)[0],
    )


def noisy() -> Case:
    """`Heteroscedastic(2)`: the exact critical value varies strongly with θ."""
    model = fab.examples.Heteroscedastic(2)

    def distance(theta: Any, x: Any) -> Any:
        return ((x - theta) ** 2).sum(1)

    return Case(
        "noisy-2",
        2,
        lambda n, rng: model.prior.sample(n, rng=rng),
        lambda n, rng: rng.uniform(-2, 2, (n, 2)),
        lambda theta, rng: model.simulate(theta, rng=rng),
        fab.Statistic(distance),
        distance,
        lambda x, rng: x + (0.3 + 0.2 * np.abs(x)) * rng.standard_normal((DRAWS, 2)),
    )


def flow(p: int) -> Case:
    """`gaussian` with the log posterior of a normalizing flow trained on 50,000 pairs."""
    case = gaussian(p)
    rng = np.random.default_rng([111, 0, p])
    theta = case.truths(PAIRS, rng)
    x = case.simulate(theta, rng)
    torch.manual_seed(111)
    network = zuko.flows.MAF(p, p, transforms=3, hidden_features=(64, 64))
    pairs = torch.tensor(theta, dtype=torch.float32), torch.tensor(x, dtype=torch.float32)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    for _ in range(3_000):
        rows = torch.randint(PAIRS, (256,))
        loss = -network(pairs[1][rows]).log_prob(pairs[0][rows]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    network.eval()
    statistic = fab.LogPosterior(network)

    def tensor(theta: Any, x: Any) -> Any:
        return -network(x.float()).log_prob(theta.float()).double()

    case.name, case.statistic, case.tensor = f"flow-{p}", statistic, tensor
    case.start = lambda x, rng: statistic.posterior.sample(DRAWS, x, rng=rng)[0]
    return case


def critical_value(calibrator: fab.Calibrator, theta: Any, smooth: bool = False) -> Any:
    """ĉ(θ) for a tensor θ (n, p), as `Calibrator.critical_values` computes it.

    The map from the network's scores to cutoffs is linear between neighboring statistics, so its
    slope is noise. With ``smooth`` the gradient has the slope over 2 `WINDOW` statistics.
    """
    method = calibrator._fitted.method
    (model,), scores = method.models, method.map
    low, high = (
        torch.from_numpy(end) for end in (model.scaler_.data_min_, model.scaler_.data_max_)
    )
    z = model.networks_[0](((theta - low) / (high - low)).clamp(0, 1))[:, 0]
    knots, values = torch.from_numpy(scores.scores), torch.from_numpy(scores.values)
    i = torch.searchsorted(knots, z.detach()).clamp(1, len(knots) - 1)
    slope = (values[i] - values[i - 1]) / (knots[i] - knots[i - 1])
    inside = values[i - 1] + slope * (z - knots[i - 1])
    if smooth:
        a, b = (i - WINDOW).clamp(min=0), (i + WINDOW).clamp(max=len(knots) - 1)
        mean = (values[b] - values[a]) / (knots[b] - knots[a])
        inside = inside.detach() + mean * (z - z.detach())
    return torch.where(z > knots[-1], values[-1] + scores.slope * (z - knots[-1]), inside)


@dataclass
class Function:
    """f at one observation, with counts of the values and of the gradients."""

    case: Case
    calibrator: fab.Calibrator
    x: Floats  # (1, p)
    values: int = 0
    gradients: int = 0
    step: Floats = field(default_factory=lambda: np.ones(1))

    def value(self, theta: Floats) -> Floats:
        """f at θ (n, p) through the public methods."""
        self.values += len(theta)
        t = self.case.statistic.paired(theta, np.repeat(self.x, len(theta), axis=0))
        return np.asarray(t - self.calibrator.critical_values(theta, LEVEL))

    def tensor(self, theta: Any, smooth: bool = False) -> Any:
        """f at a tensor θ (n, p) through PyTorch."""
        x = torch.from_numpy(self.x).expand(len(theta), -1)
        return self.case.tensor(theta, x) - critical_value(self.calibrator, theta, smooth)

    def quick(self, theta: Floats) -> Floats:
        """`value` through PyTorch, without the package's checks."""
        self.values += len(theta)
        with torch.no_grad():
            return np.asarray(self.tensor(torch.from_numpy(theta)).numpy())

    def gradient(self, theta: Floats, smooth: bool = False) -> tuple[Floats, Floats]:
        """f and ∇f at θ (n, p) through PyTorch."""
        self.gradients += len(theta)
        point = torch.from_numpy(np.array(theta)).requires_grad_()
        f = self.tensor(point, smooth)
        (slope,) = torch.autograd.grad(f.sum(), point)
        return f.detach().numpy(), slope.numpy()

    def difference(self, theta: Floats, f: float) -> Floats:
        """∇f at one θ (1, p), where f is known, by forward differences of `value`, p calls."""
        return ((self.value(theta + np.diag(self.step)) - f) / self.step)[None]


def ends_by_gradient(
    function: Function,
    method: str,
    draws: Floats,
    inside: Floats,
    iterations: int,
    keep: int | None = 3,
) -> Floats:
    """Each end by SLSQP: the largest ±θⱼ with f ≤ 0, from the farthest draw in the set, (p, 2).

    ``keep`` is the number of candidates whose membership is checked, None for all of them.
    """
    center, factor = draws.mean(axis=0), np.linalg.cholesky(np.cov(draws, rowvar=False))
    p, ends = len(center), np.empty((len(center), 2))
    value = function.value if method == "differences" else function.quick
    middle = inside[np.square((inside - center) / draws.std(axis=0)).sum(axis=1).argmin()]
    depth = -float(value(middle[None])[0])

    def slope(theta: Floats, f: float) -> Floats:
        if method == "differences":
            return function.difference(theta, f)
        return function.gradient(theta, smooth=method == "PyTorch, smooth")[1]

    for axis, side in itertools.product(range(p), (-1, 1)):
        toward = side * factor[axis]  # of z, with θ = center + factor z
        first = inside[np.argmax(side * inside[:, axis])]
        seen: dict[bytes, float] = {}

        def f(z: Floats, seen: Any = seen) -> float:
            if z.tobytes() not in seen:
                seen[z.tobytes()] = float(value((center + factor @ z)[None])[0])
            return float(seen[z.tobytes()])

        bound = {
            "type": "ineq",
            "fun": lambda z, f=f: -f(z),
            "jac": lambda z, f=f: -slope((center + factor @ z)[None], f(z)) @ factor,
        }
        found = optimize.minimize(
            lambda z, toward=toward: -toward @ z,
            np.linalg.solve(factor, first - center),
            jac=lambda z, toward=toward: -toward,
            constraints=bound,
            method="SLSQP",
            options={"maxiter": iterations, "ftol": 1e-4},
        )
        # every point seen outside the set is moved toward the middle by the chord of f, which
        # brings it inside where f is convex, and the end is the farthest member of those kept
        middle_z = np.linalg.solve(factor, middle - center)
        z = np.stack([found.x, *(np.frombuffer(key) for key in seen)])
        outside = np.maximum([f(found.x), *seen.values()], 0)
        z = middle_z + (depth / (depth + outside))[:, None] * (z - middle_z)
        tried = center + z[np.argsort(-z @ toward)[:keep]] @ factor.T
        kept = tried[function.value(tried) <= 0]
        ends[axis, int(side > 0)] = side * max([side * first[axis], *(side * kept[:, axis])])
    return ends


def radii(
    function: Function, method: str, origin: Floats, u: Floats, outer: Floats, steps: int
) -> Iterator[Floats]:
    """The radii where f crosses 0 along θ = origin + r u, after each of the steps, (rays,)."""
    low, high = np.zeros(len(u)), outer.copy()
    f_low = np.full(len(u), function.value(origin[None])[0])
    f_high = function.value(origin + high[:, None] * u)
    r, side = high, np.zeros(len(u))
    for _ in range(steps):
        if method == "bisection":
            r = 0.5 * (low + high)
        elif method == "secant":  # the Illinois rule keeps the bracket
            r = high - f_high * (high - low) / (f_high - f_low)
        if method.startswith("Newton"):
            f, slope = function.gradient(origin + r[:, None] * u, smooth="smooth" in method)
            now = r
        else:
            f, now = function.value(origin + r[:, None] * u), r
        inside = f <= 0
        if method == "secant":
            f_low = np.where(~inside & (side < 0), f_low / 2, f_low)
            f_high = np.where(inside & (side > 0), f_high / 2, f_high)
            side = np.where(inside, 1, -1)
        low, high = np.where(inside, now, low), np.where(inside, high, now)
        f_low, f_high = np.where(inside, f, f_low), np.where(inside, f_high, f)
        if method.startswith("Newton"):
            with np.errstate(divide="ignore", invalid="ignore"):
                r = now - f / np.einsum("ij,ij->i", slope, u)
            r = np.where((r > low) & (r < high), r, 0.5 * (low + high))
        yield r if method != "bisection" else 0.5 * (low + high)


def observe(case: Case, calibrator: fab.Calibrator, seed: list[int]) -> Iterator[dict[str, Any]]:
    """Every method on one observation: a record for each of its settings."""
    rng = np.random.default_rng(seed)
    x = case.simulate(case.truths(1, rng), rng)
    draws = case.start(x, rng)
    start = Function(case, calibrator, x, step=STEP * draws.std(axis=0))
    inside = draws[start.value(draws) <= 0]
    if len(inside) < 10:
        yield {"task": "none"}
        return

    def fresh() -> Function:
        return Function(case, calibrator, x, step=start.step)

    ends: list[tuple[dict[str, Any], Floats]] = []

    def run(method: str, setting: int, call: Callable[[Function], Floats]) -> None:
        function, begin = fresh(), time.perf_counter()
        found = call(function)
        seconds = time.perf_counter() - begin
        counts = {"values": function.values, "gradients": function.gradients}
        record = {"task": "ends", "method": method, "setting": setting, **counts}
        ends.append(({**record, "seconds": seconds}, found))

    def search(rounds: int, scale: int) -> Callable[[Function], Floats]:
        seeded = np.random.default_rng([*seed, rounds, scale])
        return lambda f: sets.extremes(
            lambda theta: f.value(theta) <= 0, inside, seeded, rounds, scale
        )

    for rounds, scale in ROUNDS:
        run("search", rounds * scale, search(rounds, scale))
    for n, method in itertools.product(ITERATIONS, SLOPES):
        run(method, n, lambda f, m=method, n=n: ends_by_gradient(f, m, draws, inside, n))
    run("reference", 60, search(60, 4))
    # the farthest member that any method found is the reference
    best = np.stack([found for _, found in ends])
    reference = np.column_stack([best[..., 0].min(axis=0), best[..., 1].max(axis=0)])
    length = np.ptp(reference, axis=1)[:, None]
    if case.p == 2:
        spread = 1.5 * np.abs(draws - draws.mean(axis=0)).max(axis=0)
        box = np.column_stack([draws.mean(axis=0) - spread, draws.mean(axis=0) + spread])
        for k in POINTS:
            begin = time.perf_counter()
            described = calibrator.confidence_sets(fab.Grid.regular(box, k), x, LEVEL)
            found = described.intervals()[0, 0]
            counts = {"values": k**2, "gradients": 0, "seconds": time.perf_counter() - begin}
            ends.append(({"task": "ends", "method": "grid", "setting": k, **counts}, found))
    for record, found in ends:
        error = (found - reference) * [1, -1] / length  # positive where an end falls short
        yield {**record, "errors": np.abs(error).ravel().tolist()}

    # radii, from the draw in the set nearest to the mean of those in it
    z = sets.directions(RAYS, case.p, rng)
    u = z @ np.linalg.cholesky(np.cov(draws, rowvar=False)).T
    origin = inside[np.square((inside - inside.mean(axis=0)) / draws.std(axis=0)).sum(1).argmin()]
    outer = np.full(RAYS, 1.5 * np.linalg.norm(z, axis=1).max() * 3.0)
    while (more := start.value(origin + outer[:, None] * u) <= 0).any():
        outer[more] *= 1.5
    *_, exact = radii(fresh(), "bisection", origin, u, outer, 50)
    for method in CROSSINGS:
        for step, r in enumerate(radii(fresh(), method, origin, u, outer, 20), 1):
            errors = np.abs(r / exact - 1).tolist()
            yield {"task": "radii", "method": method, "setting": step, "errors": errors}


def fit(case: Case) -> tuple[fab.Calibrator, float]:
    """The calibrator of a case and the seconds of its fit."""
    rng = np.random.default_rng([111, 1, case.p])
    theta = case.propose(PAIRS, rng)
    x = case.simulate(theta, rng)
    begin = time.perf_counter()
    calibrator = fab.Calibrator(case.statistic, levels=LEVEL, random_state=111).fit(theta, x)
    return calibrator, time.perf_counter() - begin


def checks(case: Case, calibrator: fab.Calibrator) -> float:
    """Print checks of f and ∇f on tensors, and return the cost of a gradient in values."""
    rng = np.random.default_rng([111, 2])
    theta = case.truths(256, rng)
    function = Function(case, calibrator, case.simulate(theta[:1], rng), step=np.full(case.p, 1e-6))
    f, slope = function.gradient(theta)
    own_f = function.value(theta)
    gap = np.abs(f - own_f).max()
    if case.name.startswith("flow"):
        agree = "not compared, the flow is in float32"
    else:
        apart = [
            np.abs(function.difference(theta[i : i + 1], own_f[i])[0] - slope[i]).max()
            for i in range(64)
        ]
        agree = f"{np.median(apart):.1e} median, {np.max(apart):.1e} largest"
    # ĉ = g⁻¹(network): the slope of g⁻¹ between neighboring statistics near the level
    scores = calibrator._fitted.method.map
    at = np.abs(scores.scores - 1.2816).argmin() + np.arange(-500, 500)
    slopes = np.diff(scores.values)[at] / np.diff(scores.scores)[at]
    own = torch.from_numpy(theta).requires_grad_()
    (cutoff,) = torch.autograd.grad(critical_value(calibrator, own).sum(), own)
    share = np.linalg.norm(cutoff.numpy(), axis=1) / np.linalg.norm(slope, axis=1)
    x = torch.from_numpy(np.repeat(function.x, 256, axis=0))
    seconds = {}
    for name in ("value", "gradient"):
        times = []
        for _ in range(200):
            begin = time.perf_counter()
            with torch.set_grad_enabled(name == "gradient"):
                f_now = case.tensor(own, x) - critical_value(calibrator, own)
                if name == "gradient":
                    torch.autograd.grad(f_now.sum(), own)
            times.append(time.perf_counter() - begin)
        seconds[name] = np.median(times)
    ratio = float(seconds["gradient"] / seconds["value"])
    print(f"  f on tensors less f of the package, largest: {gap:.1e}")
    print(f"  gradient less a forward difference with step 1e-6: {agree}")
    print(
        f"  slope of the normal-score map near 0.9, sd/mean over 1,000 gaps: "
        f"{slopes.std() / slopes.mean():.2f}"
    )
    print(f"  size of the gradient of the cutoff over that of f, median: {np.median(share):.3f}")
    print(f"  a value with its gradient costs {ratio:.2f} values, 256 rows")
    return ratio


def table(records: list[dict[str, Any]], ratio: float) -> None:
    """Every setting of every method, and the cheapest that reaches the accuracy."""
    rows = [r for r in records if r["task"] == "ends"]
    print("  ends       setting  mean short ± se     >1%   values  gradients  calls   ms")
    done = set()
    for method, setting in dict.fromkeys((r["method"], r["setting"]) for r in rows):
        own = [r for r in rows if (r["method"], r["setting"]) == (method, setting)]
        means = [np.mean(r["errors"]) for r in own]
        tail = np.mean([e > TAIL for r in own for e in r["errors"]])
        values, gradients = (np.mean([r[key] for r in own]) for key in ("values", "gradients"))
        reached = np.mean(means) <= SHORT and tail <= 0.01 and method not in done
        if reached:
            done.add(method)
        error = np.std(means, ddof=1) / len(own) ** 0.5
        milliseconds = 1e3 * np.mean([r["seconds"] for r in own])
        print(
            f"  {method:15} {setting:4d}  {np.mean(means):.5f} ± {error:.5f}"
            f"  {tail:6.3f}  {values:7.0f}  {gradients:7.0f}  {values + ratio * gradients:7.0f}"
            f"  {milliseconds:6.1f}{'  <- reaches it' if reached else ''}"
        )
    print("  radii: steps until 99% of the rays are within 0.1%, and the error then")
    for method in CROSSINGS:
        for step in range(1, 21):
            own = [r for r in records if r["task"] == "radii" and r["method"] == method]
            errors = np.concatenate([r["errors"] for r in own if r["setting"] == step])
            if np.quantile(errors, 0.99) <= RADIUS or step == 20:
                print(
                    f"  {method:15} {step:3d}  99%: {np.quantile(errors, 0.99):.1e}"
                    f"  largest: {errors.max():.1e}"
                )
                break


def today() -> None:
    """What the public attributes give without any change of the package."""
    from fabulous.calibration.backends import NeuralQuantile

    case, rng = gaussian(2), np.random.default_rng([111, 3])
    theta = case.propose(5_000, rng)
    x = case.simulate(theta, rng)
    point = torch.from_numpy(theta[:3].copy()).requires_grad_()
    value = case.statistic.fn(point, torch.from_numpy(x[:3]))
    print("today: statistic.fn on tensors has a gradient:", value.requires_grad)
    print(
        "  Statistic.paired of a tensor θ that requires one returns:",
        type(case.statistic.paired(point, x[:3])).__name__,
    )
    learner = NeuralQuantile(quantile=LEVEL, epochs=5, random_state=0)
    learner.fit(theta, case.statistic.paired(theta, x))
    scaled = (point - torch.from_numpy(learner.scaler_.data_min_)) / torch.from_numpy(
        learner.scaler_.data_range_
    )
    print(
        "  the network of a learner fitted alone:",
        learner.networks_[0](scaled).requires_grad,
        "and equal to predict:",
        np.allclose(learner.networks_[0](scaled)[:, 0].detach(), learner.predict(theta[:3])),
    )
    calibrator = fab.Calibrator(
        case.statistic, levels=LEVEL, random_state=0, estimator=NeuralQuantile(epochs=1)
    ).fit(theta, x)
    print(
        "  networks_ on calibrator.estimator after a fit:",
        hasattr(calibrator.estimator, "networks_"),
    )


def lines(*functions: Any) -> int:
    """Lines of code without blank ones, comments and docstrings of one line."""
    text = "".join(inspect.getsource(f) for f in functions).splitlines()
    return sum(bool(s.strip()) and not s.strip().startswith(("#", '"""')) for s in text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=int, nargs="?", help="0 to 3, all by default")
    parser.add_argument("--pilot", action="store_true")
    arguments = parser.parse_args()
    pilot = arguments.pilot
    warnings.simplefilter("ignore", fab.CalibrationWarning)
    warnings.simplefilter("ignore", fab.GridWarning)
    begin = time.process_time()
    if arguments.case in (None, 0):
        today()
        print(
            "lines of code: search",
            lines(sets.extremes, sets.elites),
            " SLSQP",
            lines(ends_by_gradient),
            " cutoff on tensors",
            lines(critical_value),
        )
    for number, make in enumerate(
        (lambda: gaussian(2), noisy, lambda: gaussian(5), lambda: flow(5))
    ):
        if arguments.case not in (None, number):
            continue
        case = make()
        calibrator, seconds = fit(case)
        print(f"\n{case.name}: fit of {PAIRS} pairs in {seconds:.1f} s")
        ratio = checks(case, calibrator)
        first, count = (900, 5) if pilot else (0, OBSERVATIONS)
        records = [
            r
            for i in range(first, first + count)
            for r in observe(case, calibrator, [111, 10 + number, i])
        ]
        print(
            f"  {count} observations, {sum(r['task'] == 'none' for r in records)} without a start"
        )
        table(records, ratio)
    print(f"\nCPU {(time.process_time() - begin) / 60:.1f} min")


if __name__ == "__main__":
    main()
