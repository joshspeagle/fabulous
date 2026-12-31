"""Loss of exact coverage when the maximum of a learned function over ν is searched (#110).

Run from the repository root with PYTHONPATH=src and OMP_NUM_THREADS=1. Each finished fit adds its
lines to run.jsonl and is not repeated. The README holds the protocol, analyze.py the tables.
"""

import argparse
import itertools
import json
import pathlib
import time
import warnings
from collections.abc import Iterator
from typing import Any

import learned
import numpy as np
import torch
from cases import LEVEL, Counts, Floats, Gaussian
from scipy import stats
from search import Counted, Found, Objective, climb, largest, poll, regular, sobol

import fabulous as fab

RECORDS = pathlib.Path(__file__).with_name("run.jsonl")
SEEDS, REPEATS, REPEATS_AT_X, STRETCH, HALF = 5, 4, 2, 0.1, 0.2
CASES: list[Gaussian | Counts] = [
    *(Gaussian(shape, q) for shape in ("inside", "edge", "two") for q in (2, 3)),
    Counts(),
    *(Gaussian("flat", q) for q in (2, 3)),
    *(Gaussian("edge", q, margin=0.1) for q in (2, 3)),
]
# the largest grid within each budget, and the coarse grid that a refinement starts from
GRIDS = {(1, 25): 25, (2, 225): 15, (2, 625): 25, (3, 225): 6, (3, 625): 8}
COARSE = {(1, 25): 9, (2, 225): 7, (2, 625): 11, (3, 225): 4, (3, 625): 6}
RANDOM = ("points", "points-clipped", "refine-1", "refine-4", "search", "climb-1", "climb-3")
ARMS = ("grid", "points", "points-clipped", "refine-1", "refine-4", "search")
# the losses at which p-values at x are read, and the probability that each stands for
STEPS = np.concatenate([np.full(30, 0.0005), np.full(10, 0.005)])
OFFSETS = np.cumsum(STEPS) - STEPS / 2


def start_points(budget: int) -> int:
    """The largest power of 2 up to a quarter of the budget, at least the four starts."""
    return max(4, 2 ** int(np.log2(budget / 4)))


def find(
    arm: str, f: Counted, budget: int, rng: np.random.Generator, slope: Objective | None = None
) -> Found:
    """One method's largest value over ν for every problem, within the budget."""
    q, n = f.q, start_points(budget)
    if arm.startswith("grid-"):
        return largest(f, regular(int(arm[5:]), q))
    if arm == "grid":
        return largest(f, regular(GRIDS[q, budget], q))
    if arm == "points":
        return largest(f, sobol(budget, q, rng))
    if arm == "points-clipped":
        return largest(f, sobol(budget, q, rng, STRETCH))
    if arm.startswith("refine-"):
        k = COARSE[q, budget]
        return poll(f, regular(k, q), budget, rng, starts=int(arm[7:]), half=1 / (k - 1))
    if arm == "search":
        return poll(f, sobol(n, q, rng, STRETCH), budget, rng, starts=4, half=HALF)
    if slope is None:
        raise ValueError(f"{arm} needs a gradient")
    cost = int(arm[6:])
    steps = (budget - n) // (8 * cost)
    return climb(f, slope, sobol(n, q, rng, STRETCH), steps, starts=8, half=HALF)


def reference(f: Objective, at_cutoff: Any, problems: int, q: int, seed: int) -> dict[str, Any]:
    """The maximum of f by two large searches and a dense grid, and how far they differ.

    ``at_cutoff(c)`` gives a cheaper function that exceeds its threshold where f exceeds c.
    """
    halves = []
    for half in range(2):
        rng = np.random.default_rng([110, 1000 + seed, half])
        counted = Counted(f, problems, q)
        points = sobol(8192, q, rng, STRETCH)
        halves.append(poll(counted, points, 8192 + 60 * 2 * q * 64, rng, starts=64, half=0.05))
    values = np.maximum(halves[0][0], halves[1][0])
    nu = np.where((halves[0][0] >= halves[1][0])[:, None], halves[0][1], halves[1][1])
    dense = regular({1: 2001, 2: 201, 3: 61}[q], q)
    raised = 0
    for i in range(0, len(dense), 8192):
        block = np.broadcast_to(dense[i : i + 8192], (problems, len(dense[i : i + 8192]), q))
        above = at_cutoff(block, values)
        for row in np.flatnonzero(above.any(axis=1)):
            # f takes every problem at once, so the row's points go to all of them
            points = block[row][above[row]]
            found = f(np.broadcast_to(points, (problems, *points.shape)))[row]
            if found.max() > values[row]:
                values[row], nu[row], raised = found.max(), points[found.argmax()], raised + 1
    return {"values": values, "nu": nu, "halves": [half[0] for half in halves], "raised": raised}


def on_face(nu: Floats) -> float:
    """The share of maxima within 0.2% of an end of a nuisance's range.

    A network is constant beyond the outermost calibration pairs, so the end itself is a tie.
    """
    return float(((nu < 0.002) | (nu > 0.998)).any(axis=1).mean())


def finished(case: Any, calibrator: Any, theta: Floats, cutoffs: Floats) -> Floats:
    """The cutoffs that the package would use, moved to a discrete statistic's values."""
    atoms = calibrator._fitted.atoms
    if atoms is None:
        return cutoffs
    return atoms.project(cutoffs[:, None], theta[:, None], calibrator._fitted.method)[:, 0]


def plan(case: Any, at_x: bool) -> list[tuple[str, int]]:
    """The methods and budgets run on one case."""
    if case.q == 1:
        return [("grid-9", 9), ("grid-15", 15), *((arm, 25) for arm in ARMS)]
    arms = [("grid-9", 9**case.q), *((arm, 625) for arm in ARMS)]
    if at_x:
        return arms
    arms += [("grid-15", 15**case.q), *((a, 225) for a in ("grid", "points-clipped", "search"))]
    if case.name == "two-3":
        arms += [("search", 100)]
        arms += [(f"climb-{cost}", b) for cost in (1, 3) for b in (100, 225, 625)]
    return arms


def measure_cutoffs(case: Any, calibrator: Any, seed: int, kind: str) -> tuple[list[dict], Floats]:
    """Records of every method that maximizes ĉ(θ, ν), and the reference's cutoffs."""
    theta = case.thetas()
    f = learned.cutoffs(case, calibrator, theta)
    alpha = 1 - LEVEL

    def at_cutoff(nu: Floats, c: Floats) -> Any:
        if kind == "quantile":
            return f(nu) > c[:, None]
        # p̂ at the cutoff exceeds α where ĉ exceeds it, without a bisection
        return learned.pvalues(case, calibrator, theta, c)(nu) > alpha * (1 + 1e-9)

    top = reference(f, at_cutoff, len(theta), case.q, seed)
    slope = learned.gradient(case, calibrator, theta) if case.name == "two-3" else None
    found, faces, calls = {}, {}, {}
    for arm, budget in plan(case, at_x=False):
        results = []
        for repeat in range(REPEATS if arm in RANDOM else 1):
            counted = Counted(f, len(theta), case.q)
            rng = np.random.default_rng([110, seed, repeat])
            results.append(find(arm, counted, budget, rng, slope))
        if counted.calls > budget:
            raise RuntimeError(f"{arm} used {counted.calls} of {budget} evaluations")
        found[arm, budget] = np.array([value for value, _ in results])
        faces[arm, budget] = float(np.mean([on_face(nu) for _, nu in results]))
        calls[arm, budget] = counted.calls
    values = np.maximum(top["values"], np.max([v.max(axis=0) for v in found.values()], axis=0))
    exact = case.exact(theta)

    def coverage(cutoffs: Floats) -> Floats:
        return case.coverage(theta, finished(case, calibrator, theta, cutoffs))

    best = coverage(values)
    base = {"case": case.name, "function": kind, "seed": seed}
    first, second = (coverage(half) for half in top["halves"])
    records = [
        base
        | summary([values], best, coverage, exact)
        | {
            "arm": "reference",
            "faces": on_face(top["nu"]),
            "halves_differ": float(np.abs(first - second).max()),
            "raised_by_grid": top["raised"],
            "raised_by_arm": int((values > top["values"]).sum()),
            "raise": float((best - coverage(top["values"])).max()),
        }
    ]
    if isinstance(case, Gaussian) and case.shape != "flat":
        # the learned function read at the ν with the largest exact critical value
        low, high = case.box.T
        at = (case.least_favorable(theta)[0] - low) / (high - low)
        records.append(
            base | {"arm": "at-peak"} | summary([f(at[:, None])[:, 0]], best, coverage, exact)
        )
    for arm, budget in found:
        records.append(
            base
            | {"arm": arm, "budget": budget, "calls": calls[arm, budget]}
            | {"faces": faces[arm, budget]}
            | summary(found[arm, budget], best, coverage, exact)
        )
    return records, values


def summary(found: Any, best: Floats, coverage: Any, exact: Floats) -> dict[str, Any]:
    """The losses and coverage of one method's cutoffs, one row per repeat."""
    covered = np.array([coverage(cutoffs) for cutoffs in found])
    loss = best - covered
    return {
        "worst_loss": loss.max(axis=1).tolist(),
        "mean_loss": float(loss.mean()),
        "coverage_worst": float(covered.min(axis=1).mean()),
        "coverage_mean": float(covered.mean()),
        # √c is half the length of the Gaussian cases' sets
        "length": float(np.sqrt(np.asarray(found) / exact).mean()),
    }


def measure_at_x(case: Any, calibrator: Any, seed: int, cutoffs: Floats) -> list[dict]:
    """Records of every method that maximizes p̂(x; θ, ν) for each statistic and θ."""
    theta = case.thetas()
    base = {"case": case.name, "function": "pvalue at x", "seed": seed}
    if isinstance(case, Gaussian):
        scales = case.least_favorable(theta)[1] ** 2
        top = stats.chi2(1).cdf(cutoffs / scales)
        t = stats.chi2(1).ppf(top[:, None] - OFFSETS) * scales[:, None]  # (θ, offsets)
        read, weights = t, np.broadcast_to(STEPS, t.shape)
    else:
        # every count in the signal region: the sets, and so the coverage, are read from them
        counts = np.arange(300.0)
        x = np.column_stack([counts, np.zeros(300)])
        t = calibrator.statistic_.grid(theta[:, None], x).T
        read = np.empty_like(t)
        fitted = calibrator._fitted
        for columns, below, value, _ in fitted.atoms.around(t.T, theta[:, None]):
            read[columns] = fitted.method.discrete_points(t.T[:, columns], below, value).T
        inside = t <= finished(case, calibrator, theta, cutoffs)[:, None]
        nu = np.linspace(*case.box[0], 41)
        means = case.model.background * nu[:, None] + case.model.signal * theta
        pmf = stats.poisson(means[..., None]).pmf(counts)  # (41, θ, counts)
        top = (pmf * inside).sum(axis=2).min(axis=0)
    rows = np.repeat(theta, t.shape[1])
    f = learned.pvalues(case, calibrator, rows, read.ravel())
    records = []
    for arm, budget in plan(case, at_x=True):
        losses, deepest = [], 0.0
        for repeat in range(REPEATS_AT_X if arm in RANDOM else 1):
            counted = Counted(f, len(rows), case.q)
            values, _ = find(arm, counted, budget, np.random.default_rng([110, seed, repeat]))
            accepted = values.reshape(t.shape) > 1 - LEVEL
            if isinstance(case, Gaussian):
                losses.append((weights * ~accepted).sum(axis=1))
                deepest = max(deepest, float((~accepted[:, -1]).mean()))
            else:
                losses.append(top - (pmf * accepted).sum(axis=2).min(axis=0))
        loss = np.array(losses)
        records.append(
            base
            | {"arm": arm, "budget": budget, "calls": counted.calls}
            | {"worst_loss": loss.max(axis=1).tolist(), "mean_loss": float(loss.mean())}
            | {"beyond_range": deepest}
        )
    return records


def timing() -> dict[str, float]:
    """Seconds for p-values and critical values on `two` at q = 3, one thread."""
    case = Gaussian("two", 3)
    calibrator = case.fit("pvalue", 0)
    rng = np.random.default_rng(110)
    theta = np.linspace(-4.5, 4.5, 101)
    x = rng.uniform(-5, 5, (100, 1))
    statistics = (x - theta) ** 2
    seconds = {}

    def clock(name: str, call: Any) -> None:
        start = time.perf_counter()
        call()
        seconds[name] = time.perf_counter() - start

    f = learned.cutoffs(case, calibrator, theta)
    at_x = learned.pvalues(case, calibrator, np.tile(theta, 100), statistics.ravel())
    fitted = calibrator._fitted
    clock("warm-up", lambda: f(np.zeros((101, 10, 3))))
    for k in (8, 9, 15):
        nu = case.box[0, 0] + 2 * regular(k, 3)
        shared = type(fitted)(**{**vars(fitted), "nuisance_points": nu})
        clock(
            f"p-values, grid {k}",
            lambda shared=shared: shared._largest_pvalues(statistics, theta[:, None], None),
        )
        clock(f"cutoffs, grid {k}", lambda k=k: largest(Counted(f, 101, 3), regular(k, 3)))
    clock("p-values, search", lambda: find("search", Counted(at_x, statistics.size, 3), 625, rng))
    clock("cutoffs, search", lambda: find("search", Counted(f, 101, 3), 625, rng))
    quantile = learned.cutoffs(case, case.fit("quantile", 0), theta)
    clock("quantile, grid 15", lambda: largest(Counted(quantile, 101, 3), regular(15, 3)))
    clock("quantile, search", lambda: find("search", Counted(quantile, 101, 3), 625, rng))
    # the cost of a gradient, for #111, on 20,200 points
    nu = rng.uniform(size=(101, 200, 3))
    for name, fitted_case in (("quantile", case.fit("quantile", 0)), ("pvalue", calibrator)):
        value = learned.cutoffs(case, fitted_case, theta)
        slope = learned.gradient(case, fitted_case, theta)
        slope(nu)
        clock(f"{name}, 20,200 values", lambda value=value: value(nu))
        clock(f"{name}, 20,200 values and gradients", lambda slope=slope: slope(nu))
    return seconds


def jobs() -> Iterator[tuple[Any, str, int]]:
    """Every fit of the protocol."""
    yield from itertools.product(CASES, ("quantile", "pvalue"), range(SEEDS))


def main() -> None:
    """Run the fits that are missing, up to a time limit, or the timing."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, default=0, help="which of --parts to run")
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=8.0, help="start no fit after this")
    parser.add_argument("--timing", action="store_true")
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    warnings.simplefilter("ignore", fab.CalibrationWarning)
    if arguments.timing:
        print(json.dumps(timing(), indent=1))
        return
    lines = RECORDS.read_text().splitlines() if RECORDS.exists() else []
    records = [json.loads(line) for line in lines]
    done = {(r["case"], r["function"], r["seed"]) for r in records}
    start = time.monotonic()
    for i, (case, method, seed) in enumerate(jobs()):
        if i % arguments.parts != arguments.part or (case.name, method, seed) in done:
            continue
        if time.monotonic() - start > 60 * arguments.minutes:
            break
        clock = time.process_time()
        calibrator = case.fit(method, seed)
        found, cutoffs = measure_cutoffs(case, calibrator, seed, method)
        if method == "pvalue":
            found += measure_at_x(case, calibrator, seed, cutoffs)
        with RECORDS.open("a") as file:
            file.write("".join(json.dumps(record) + "\n" for record in found))
        print(case.name, method, seed, f"{time.process_time() - clock:.0f} s", flush=True)


if __name__ == "__main__":
    main()
