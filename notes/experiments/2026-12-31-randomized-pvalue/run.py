"""Coverage of plain and randomized sets of the "pvalue" method on discrete statistics.

Question: does p = P(Λ > t) + U · P(Λ = t), read from the learned survival function halfway
between atoms, cover exactly and never below nominal? The README states the protocol.

Result: no. It is a trade-off. The sets are smaller and their coverage is closer to nominal on
average over θ, but the coverage at the worst θ falls further below nominal, by up to 0.03 at
50,000 pairs. The plain sets' extra coverage no longer offsets the error of the learned function.

Run from the repository root, with PYTHONPATH=src and OMP_NUM_THREADS=1. A finished fit is
kept in run.jsonl and not repeated.

    python notes/experiments/2026-12-31-randomized-pvalue/run.py --check
    python notes/experiments/2026-12-31-randomized-pvalue/run.py --example counting
    python notes/experiments/2026-12-31-randomized-pvalue/run.py --example onoff
"""

import argparse
import dataclasses
import functools
import json
import pathlib
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats

import fabulous as fab
from fabulous._arrays import with_nuisance
from fabulous.calibration import _base, _discrete

FloatArray = npt.NDArray[np.float64]

LEVELS = np.array([0.68, 0.90, 0.95])
PAIRS = (2_000, 10_000, 50_000)
SEEDS = range(10, 30)
NUISANCE_GRID = np.linspace(0.6, 1.4, 9)[:, None]
CALIBRATION_NUISANCE = (0.52, 1.48)
RECORDS = pathlib.Path(__file__).with_name("run.jsonl")


@dataclasses.dataclass(frozen=True)
class Problem:
    """An example with everything needed to sum over its counts.

    Attributes:
        model: The example of `fabulous.examples`.
        statistic: Its statistic, which depends on the first count alone.
        theta: The evaluation grid, shape (m, 1).
        nuisance: The grid of ν, shape (g, q), with q = 0 without a nuisance.
        x: One observation for each count, shape (k, event).
        t: The statistic at each count and θ, shape (k, m).
        pmf: The probability of each count at each θ and ν, shape (k, m, g).
    """

    model: Any
    statistic: fab.Statistic
    theta: FloatArray
    nuisance: FloatArray
    x: FloatArray
    t: FloatArray
    pmf: FloatArray


def problem(name: str) -> Problem:
    """Build the example `name`, "counting" or "onoff"."""
    model: Any
    if name == "counting":
        model = fab.examples.Counting()
        statistic = model.statistic()
        theta = np.linspace(0, 5, 200)[:, None]
        nuisance = np.empty((1, 0))
        mean = model.background + model.signal * theta
    else:
        model = fab.examples.OnOff()
        statistic = model.statistic("fixed_background")
        theta = np.linspace(0, 5, 101)[:, None]
        nuisance = NUISANCE_GRID
        mean = model.background * nuisance.T + model.signal * theta
    counts = np.arange(stats.poisson(mean.max()).isf(1e-15) + 2)
    x = counts[:, None]
    if name == "onoff":
        # the statistic ignores the second count
        x = np.column_stack([counts, np.full(len(counts), model.background)])
    pmf = stats.poisson(mean).pmf(counts[:, None, None])
    t = np.asarray(statistic.grid(theta, x), np.float64)
    return Problem(model, statistic, theta, nuisance, x, t, pmf)


def exact_bounds(case: Problem) -> tuple[FloatArray, FloatArray]:
    """P(Λ > t) and P(Λ ≥ t) at each count, θ and ν from the model's law, (k, m, g)."""
    upper, lower = np.empty_like(case.pmf), np.empty_like(case.pmf)
    typical = _base.typical_size(case.t.ravel())
    for j, values in enumerate(case.t.T):
        order = np.argsort(values)
        # counts whose values differ by rounding alone share an edge, so they are one atom
        edges = _discrete.upper_edges(values[order], typical)
        first = np.searchsorted(edges, edges, side="left")
        last = np.searchsorted(edges, edges, side="right")
        tail = np.cumsum(case.pmf[order[::-1], j], axis=0)[::-1]
        tail = np.concatenate([tail, np.zeros_like(tail[:1])])
        upper[order, j], lower[order, j] = tail[first], tail[last]
    return lower, upper


def learned_bounds(
    calibrator: fab.Calibrator, case: Problem
) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Estimate P(Λ > t) and P(Λ ≥ t) at each count, θ and ν, halfway between atoms.

    Args:
        calibrator: A fitted "pvalue" calibrator of a discrete statistic.
        case: The example.

    Returns:
        The two estimates, shape (k, m, g), and which t lie above every value that the
        calibration observations take at θ, shape (k, m).
    """
    fitted: Any = calibrator._fitted
    below, value, edge = (np.empty_like(case.t) for _ in range(3))
    for columns, *near in fitted.atoms.around(case.t, case.theta):
        below[:, columns], value[:, columns], edge[:, columns] = near
    above = np.empty_like(case.t)
    for columns, _, following, _ in fitted.atoms.around(np.nextafter(edge, np.inf), case.theta):
        above[:, columns] = following
    # t is the atom `value` up to the package's tolerance, or lies strictly between atoms
    with np.errstate(invalid="ignore"):
        at_atom = case.t >= value - (edge - value)
    unseen = np.isposinf(value)
    following = np.where(at_atom, above, value)
    lower_read = fitted.method.discrete_points(case.t, below, value)
    # an infinite point has the p-value 0, since no calibration statistic is infinite
    upper_read = np.where(np.isposinf(following), np.inf, (case.t + following) / 2)
    upper = _survival(fitted, lower_read, case)
    lower = _survival(fitted, upper_read, case)
    if (lower > upper).any():
        raise RuntimeError("P(Λ > t) exceeds P(Λ ≥ t)")
    return lower, upper, unseen


def _survival(fitted: Any, points: FloatArray, case: Problem) -> FloatArray:
    """Ĝ at `points` (k, m), for every ν of the grid: (k, m, g)."""
    g = len(case.nuisance)
    theta = with_nuisance(case.theta, case.nuisance)
    values = fitted.method.pvalues(np.repeat(points, g, axis=1), theta)
    return np.asarray(values, np.float64).reshape(*points.shape, g)


def acceptance(lower: FloatArray, upper: FloatArray) -> FloatArray:
    """The probability over U that max_ν [lower + U (upper − lower)] > α, (levels, k, m).

    Each term increases in U, so the set holds θ when U exceeds the smallest threshold,
    and the probability is the largest over ν. Equal bounds give the plain sets.
    """
    accepted = []
    for alpha in 1 - LEVELS:
        width = upper - lower
        share = np.divide(upper - alpha, width, out=np.zeros_like(width), where=width > 0)
        share = np.where(width > 0, np.clip(share, 0, 1), upper > alpha)
        accepted.append(share.max(axis=2))
    return np.stack(accepted)


def summary(accepted: FloatArray, case: Problem) -> dict[str, list[float]]:
    """Coverage and expected volume of sets with acceptance probabilities (levels, k, m)."""
    covered = np.einsum("lkm,kmg->lmg", accepted, case.pmf)
    local = covered.min(axis=2)
    # the length of the set of each count on the range of θ, by the trapezoid rule
    volume = np.trapezoid(accepted, case.theta[:, 0], axis=2)
    expected = np.einsum("lk,kmg->lmg", volume, case.pmf).mean(axis=(1, 2))
    return {
        "mean": local.mean(axis=1).tolist(),
        "worst": local.min(axis=1).tolist(),
        "worst_at": case.theta[local.argmin(axis=1), 0].tolist(),
        "error": np.abs(local - LEVELS[:, None]).mean(axis=1).tolist(),
        "mean_all": covered.mean(axis=(1, 2)).tolist(),
        "volume": expected.tolist(),
    }


def fit(name: str, case: Problem, pairs: int, seed: int) -> fab.Calibrator:
    """Fit the default "pvalue" calibrator on `pairs` new pairs."""
    rng = np.random.default_rng([seed, pairs])
    options: dict[str, Any] = {}
    if name == "counting":
        theta = case.model.prior.sample(pairs, rng=rng)
    else:
        low, high = CALIBRATION_NUISANCE
        theta = rng.uniform([0, low], [case.model.theta_max, high], (pairs, 2))
        options["nuisance_grid"] = case.nuisance
    x = case.model.simulate(theta, rng=rng)
    calibrator = fab.Calibrator(case.statistic, method="pvalue", random_state=rng, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        return calibrator.fit(theta, x)


def measure(name: str, case: Problem, pairs: int, seed: int) -> dict[str, Any]:
    """Fit once and summarize the plain and the randomized sets."""
    start = time.process_time()
    calibrator = fit(name, case, pairs, seed)
    lower, upper, unseen = learned_bounds(calibrator, case)
    probability = (case.pmf * unseen[..., None]).sum(axis=0)
    cautious = np.where(unseen[..., None], upper, lower)
    # p̂ of the plain sets there, the largest over ν
    beyond = upper.max(axis=2)[unseen]
    return {
        "example": name,
        "pairs": pairs,
        "seed": seed,
        "plain": summary(acceptance(upper, upper), case),
        "randomized": summary(acceptance(lower, upper), case),
        "cautious": summary(acceptance(cautious, upper), case),
        "unseen_mean": float(probability.mean()),
        "unseen_most": float(probability.max()),
        "unseen_pvalue": float(beyond.max(initial=0)),
        "cpu": round(time.process_time() - start, 1),
    }


def exact(name: str, case: Problem) -> dict[str, Any]:
    """Summarize the sets with exact p-values."""
    lower, upper = exact_bounds(case)
    return {
        "example": name,
        "pairs": None,
        "seed": None,
        "plain": summary(acceptance(upper, upper), case),
        "randomized": summary(acceptance(lower, upper), case),
    }


def check() -> None:
    """Run the two checks of the protocol, on a seed that the experiment does not use."""
    for name in ("counting", "onoff"):
        case = problem(name)
        lower, upper = exact_bounds(case)
        covered = np.einsum("lkm,kmg->lmg", acceptance(lower, upper), case.pmf)
        error = np.abs(covered - LEVELS[:, None, None])
        print(f"{name}: exact randomized coverage, largest distance from nominal {error.max():.1e}")
        for g in range(len(case.nuisance)):
            one = dataclasses.replace(case, pmf=case.pmf[..., [g]])
            single = acceptance(lower[..., [g]], upper[..., [g]])
            covered = np.einsum("lkm,kmg->lmg", single, one.pmf)
            if np.abs(covered - LEVELS[:, None, None]).max() > 1e-9:
                raise RuntimeError(f"exact randomized sets of {name} at one ν are not exact")
        calibrator = fit(name, case, 2_000, 99)
        plain = acceptance(*[learned_bounds(calibrator, case)[1]] * 2)
        k, m = case.t.shape
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)
            inside = calibrator.contains(
                np.tile(case.theta, (k, 1)), np.repeat(case.x, m, axis=0), LEVELS
            )
        differ = (inside.T.reshape(plain.shape) != plain).sum()
        print(f"{name}: plain sets differ from Calibrator.contains in {differ} of {plain.size}")


def main() -> None:
    """Run the checks, or the fits of one example that run.jsonl does not hold."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--example", choices=("counting", "onoff"))
    parser.add_argument("--pairs", nargs="+", type=int, default=PAIRS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    arguments = parser.parse_args()
    if arguments.check:
        check()
        return
    lines = RECORDS.read_text(encoding="utf-8").splitlines() if RECORDS.exists() else []
    done = {(r["example"], r["pairs"], r["seed"]) for r in map(json.loads, lines)}
    name = arguments.example
    case = problem(name)
    records: list[Callable[[], dict[str, Any]]] = []
    if (name, None, None) not in done:
        records.append(functools.partial(exact, name, case))
    for pairs in arguments.pairs:
        for seed in arguments.seeds:
            if (name, pairs, seed) not in done:
                records.append(functools.partial(measure, name, case, pairs, seed))
    for record in records:
        line = json.dumps(record())
        with RECORDS.open("a", encoding="utf-8") as file:
            file.write(line + "\n")


if __name__ == "__main__":
    main()
