"""Describe the sets of paired replicates by every method and record the errors (#106).

    python run.py matched-5 0 2000            # replicates 0 to 1999 of a case
    python run.py matched-5 0 500 --budget 31250
    python run.py fitted 0 1                  # the calibrators 0 to 0, 80 replicates each

A line of the record is one method on one observation. The records go to raw/.
"""

import argparse
import functools
import json
import pathlib
import time
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import cases
import numpy as np
import sets

import fabulous as fab

HERE = pathlib.Path(__file__).parent
DRAWS = 2_000  # posterior draws of each observation
METHODS = ("draws", "rays", "tree", "grid")
FIT_PAIRS, FIT_REPLICATES, FIT_REFERENCES = 50_000, 80, 16


def budget(p: int) -> int:
    """The largest number of calls for one observation."""
    return 125_000 if p > 2 else 20_000


def describe(
    method: str,
    member: sets.Member,
    shape: sets.Ellipsoid,
    pool: sets.Floats,
    n: int,
    rng: np.random.Generator,
) -> sets.Description:
    """One method's description of the set in the ellipsoid, for about n calls."""
    if method == "draws":
        return sets.draws(member, shape, n, rng)
    if method == "rays":
        return sets.rays(member, shape, pool, n, rng)
    return sets.tree(member, shape, n, rng, refine=method == "tree")


def records(
    problem: cases.Problem, total: int, seed: list[int], methods: tuple[str, ...] = METHODS
) -> Iterator[dict[str, Any]]:
    """The errors of every method on one observation, all from the same ellipsoid."""
    p = len(problem.theta)
    truth = problem.theta
    inside = bool(problem.member(truth[None])[0])
    member = sets.Member(problem.member)
    start = time.perf_counter()
    shape, pool = sets.locate(member, problem.posterior, np.random.default_rng([*seed, 0]))
    located, seconds = member.calls, time.perf_counter() - start
    common = {"exact": inside, "volume": problem.volume, "located": located}
    length = np.ptp(problem.interval, axis=1)[:, None]
    for number, method in enumerate(methods, 1):
        if shape is None:
            yield {"method": method, **common, "found": False, "calls": located}
            continue
        rng = np.random.default_rng([*seed, number])
        member = sets.Member(problem.member)
        left = total - located - sets.extremes_calls(p)
        if total < budget(p):  # the start alone may use a reduced budget up
            left = max(left, 2_000)
        start = time.perf_counter()
        said = describe(method, member, shape, pool, left, rng)
        middle, described = time.perf_counter(), member.calls
        searched = sets.extremes(member, said.inside, rng) if len(said.inside) else said.interval
        end, calls = time.perf_counter(), located + member.calls
        line = {
            "method": method,
            **common,
            "found": True,
            "calls": calls,
            "described": described,
            "seconds": round(seconds + end - start, 4),
            "searching": round(end - middle, 4),
            "stored": said.stored(truth),
            "reach": said.reach(truth),
            "estimate": said.volume,
            **said.flags,
        }
        for name, interval in (("own", said.interval), ("searched", searched)):
            # positive where an end falls short of the exact one, in units of the length
            short = (interval - problem.interval) * [1, -1] / length
            line[f"{name}_short"] = float(short.mean())
            line[f"{name}_error"] = float(np.abs(short).mean())
            line[f"{name}_worst"] = float(np.abs(short).max())
            line[f"{name}_box"] = bool(
                ((interval[:, 0] <= truth) & (truth <= interval[:, 1])).all()
            )
        yield line


def exact_case(name: str, first: int, last: int, total: int | None) -> Iterator[dict[str, Any]]:
    """The records of the replicates first to last − 1 of a case with an exact set."""
    case, number = cases.CASES[name](), list(cases.CASES).index(name)
    for i in range(first, last):
        problem = case.problem(np.random.default_rng([106, number, i]), DRAWS)
        size = total or budget(case.p)
        for line in records(problem, size, [106, number, i]):
            yield {"case": name, "budget": size, "replicate": i, **line}


def contains(calibrator: fab.Calibrator, x: sets.Floats, theta: sets.Floats) -> Any:
    """Whether each θ, shape (n, p), is in the learned set of the one observation x."""
    return calibrator.contains(theta, np.repeat(x, len(theta), axis=0), cases.LEVEL)


def fitted_problem(
    member: Callable[[sets.Floats], Any], problem: cases.Problem, reference: bool, seed: list[int]
) -> cases.Problem:
    """The problem with a learned set, whose volume and ends come from a long run, or are NaN."""
    p = len(problem.theta)
    learned = cases.Problem(
        problem.theta, member, problem.posterior, np.nan, np.full((p, 2), np.nan)
    )
    if reference:
        rng = np.random.default_rng([*seed, 9])
        counted = sets.Member(member)
        shape, _ = sets.locate(counted, problem.posterior, rng)
        assert shape is not None
        shape.radius *= 1.05
        long = sets.draws(counted, shape, 500_000, rng)
        learned.volume = long.volume
        learned.interval = sets.extremes(counted, long.inside, rng, rounds=30, scale=4)
    return learned


def fitted_case(first: int, last: int) -> Iterator[dict[str, Any]]:
    """The records for the sets of calibrators fitted with seeds first to last − 1."""
    model = fab.examples.GaussianMean(5)
    statistic = fab.Waldo.from_moments(model.posterior.mean, model.posterior.cov)
    case, number = cases.Gaussian(5), len(cases.CASES)
    for fit in range(first, last):
        rng = np.random.default_rng([106, number, fit])
        theta = 3.0 * rng.standard_normal((FIT_PAIRS, 5))
        x = model.simulate(theta, rng=rng)
        calibrator = fab.Calibrator(statistic, levels=cases.LEVEL, random_state=fit)
        calibrator.fit(theta, x)
        for i in range(FIT_REPLICATES):
            seed = [106, number, fit, i]
            draw = np.random.default_rng(seed)
            truth = model.prior.sample(1, rng=draw)
            observed = model.simulate(truth, rng=draw)

            member = functools.partial(contains, calibrator, observed)
            c = model.posterior.mean(observed)[0]
            noise = draw.standard_normal((DRAWS, 5))
            problem = cases.Problem(truth[0], member, c + case.sd * noise, np.nan, np.empty(0))
            learned = fitted_problem(member, problem, i < FIT_REFERENCES, seed)
            for line in records(learned, budget(5), seed, METHODS[:3]):
                yield {"case": "fitted", "budget": budget(5), "fit": fit, "replicate": i, **line}


def main() -> None:
    """Run the replicates asked for."""
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=[*cases.CASES, "fitted"])
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "raw")
    arguments = parser.parse_args()
    # far from the set the ellipsoid may leave the calibration's range
    warnings.simplefilter("ignore", fab.CalibrationWarning)
    if arguments.case == "fitted":
        lines = fitted_case(arguments.first, arguments.last)
    else:
        lines = exact_case(arguments.case, arguments.first, arguments.last, arguments.budget)
    arguments.out.mkdir(exist_ok=True)
    suffix = f"-{arguments.budget}" if arguments.budget else ""
    path = arguments.out / f"{arguments.case}{suffix}-{arguments.first}-{arguments.last}.jsonl"
    with path.open("w") as file:
        for line in lines:
            file.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
