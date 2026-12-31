"""Later tests of the search for the maximum over ν, which are outside the protocol (#110).

Run from the repository root with PYTHONPATH=src and OMP_NUM_THREADS=1, one part at a time. The
lines of the parts `exact`, `learned` and `timing`, in this order, are later.out. The level, the
21 values of θ, the law of the statistic and the worst loss are those of the experiment.
"""

import argparse
import time
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any

import learned
import numpy as np
import torch
from cases import LEVEL, Floats, Gaussian, scale
from scipy import stats
from search import Counted, Found, Objective, largest, poll, regular, sobol

import fabulous as fab
from fabulous.calibration.backends import boosting_quantile

Scale = Callable[[Floats, Floats], Floats]
BUDGET, REPEATS, REPEATS_EXACT = 625, 4, 20
COARSE = {2: 11, 3: 6, 4: 4}
GRIDS = {1: (9, 17, 25), 2: (9, 15, 25, 41), 3: (8, 9, 15, 25, 41), 4: (5, 9, 15)}
DENSE = {1: 4001, 2: 201, 3: 61, 4: 21}
THETA = np.linspace(-4.5, 4.5, 21)
SHAPES = ["flat", "inside", "edge", "two"]
_POINTS = 8192


class Shared:
    """A generator whose random directions are the same for every problem (θ) of `poll`."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def standard_normal(self, shape: tuple[int, ...]) -> Floats:
        """Draws of shape (T, ...) that repeat one draw along the first axis."""
        return np.broadcast_to(self.rng.standard_normal((1, *shape[1:])), shape)


def ridge(width: float, theta: Floats, nu: Floats) -> Floats:
    """σ with a narrow oblique ridge, along which it rises slowly to one maximum of 1.5, (N,)."""
    q = nu.shape[1]
    along = np.array([1.0, 2.0, -1.5, 0.7])[:q]
    along /= np.linalg.norm(along)
    offset = nu - 0.25 * np.sin(0.4 * theta[:, None] + 2.0 * np.arange(q))
    position = offset @ along
    across = np.sum((offset - position[:, None] * along) ** 2, axis=1)
    rise = np.exp(-0.5 * ((position - 0.2) / 0.6) ** 2)
    return 1 + 0.5 * rise * np.exp(-0.5 * across / width**2)


def two_moved(shift: float, theta: Floats, nu: Floats) -> Floats:
    """σ of the case `two` with both maxima moved by ``shift`` along every axis, (N,)."""
    q = nu.shape[1]
    center = 0.55 + shift + 0.05 * np.sin(0.4 * theta[:, None] + 2.0 * np.arange(q))
    heights = 0.5 + 0.05 * np.array([[1.0], [-1.0]]) * np.sin(0.8 * theta)
    bumps = [np.exp(-0.5 * np.sum(((nu - c) / 0.4) ** 2, axis=1)) for c in (center, -center)]
    return 1 + heights[0] * bumps[0] + heights[1] * bumps[1]


def exact(sigma: Scale) -> Objective:
    """The exact critical value at ν (T, m, q) in the unit box, (T, m)."""

    def function(nu: Floats) -> Floats:
        rows = 2 * nu.reshape(-1, nu.shape[2]) - 1
        values = sigma(np.repeat(THETA, nu.shape[1]), rows) ** 2
        return stats.chi2(1).ppf(LEVEL) * values.reshape(nu.shape[:2])

    return function


def fit(shape: str, q: int, seed: int, pairs: int, estimator: Any = None) -> Objective:
    """ĉ(θ, ν) by "quantile". With 10,000 pairs they are those of the experiment."""
    rng = np.random.default_rng([110, SHAPES.index(shape), q, seed])
    theta, nu = rng.uniform(-5, 5, pairs), rng.uniform(-1, 1, (pairs, q))
    t = (scale(shape, theta, nu) * rng.standard_normal(pairs)) ** 2
    calibrator = fab.Calibrator(levels=LEVEL, estimator=estimator, random_state=rng)
    calibrator.fit_statistics(np.column_stack([theta, nu]), t)
    return learned.cutoffs(Gaussian(shape, q), calibrator, THETA)


def on_grid(f: Objective, k: int, q: int) -> Floats:
    """The largest value over a grid of k points per axis, in blocks, (T,)."""
    points = regular(k, q)
    blocks = [points[i : i + _POINTS] for i in range(0, len(points), _POINTS)]
    return np.max([largest(Counted(f, len(THETA), q), block)[0] for block in blocks], axis=0)


def refine(f: Objective, q: int, rng: Any, problems: int = len(THETA)) -> Found:
    """*refine 4* of the experiment, extended to q = 4 with 4 points per axis."""
    k = COARSE[q]
    counted = Counted(f, problems, q)
    return poll(counted, regular(k, q), BUDGET, rng, starts=4, half=1 / (k - 1))


def top(f: Objective, q: int, found: list[Floats]) -> Floats:
    """The largest of two large searches, a dense grid and the values already found, (T,)."""
    values = [*found, on_grid(f, DENSE[q], q)]
    for half in range(2 if q > 1 else 0):
        rng = np.random.default_rng([110, 2000, half])
        points = sobol(_POINTS, q, rng, 0.1)
        budget = _POINTS + 60 * 2 * q * 64
        values.append(poll(Counted(f, len(THETA), q), points, budget, rng, starts=64, half=0.05)[0])
    return np.max(values, axis=0)


def losses(f: Objective, sigma: Scale, q: int, repeats: int = REPEATS) -> dict[str, Floats]:
    """The worst loss of coverage over θ of each method, one value per repeat."""
    found = {f"{k} per axis": [on_grid(f, k, q)] for k in GRIDS[q]}
    if q > 1:
        streams = [[110, 3000, repeat] for repeat in range(repeats)]
        found["refine 4"] = [refine(f, q, np.random.default_rng(s))[0] for s in streams]
        found["shared"] = [refine(f, q, Shared(np.random.default_rng(s)))[0] for s in streams]
    # the largest exact critical value over ν, where the sets are least likely to cover
    peak = top(exact(sigma), q, [])

    def coverage(cutoffs: Floats) -> Floats:
        return stats.chi2(1).cdf(stats.chi2(1).ppf(LEVEL) * cutoffs / peak)

    best = coverage(top(f, q, [value for values in found.values() for value in values]))
    return {
        arm: np.array([(best - coverage(value)).max() for value in values])
        for arm, values in found.items()
    }


def show(name: str, fits: list[dict[str, Floats]]) -> None:
    """One line per method: a mean ± SE over the fits, or the range over the repeats."""
    print(name)
    for arm in fits[0]:
        if len(fits) == 1:
            values = fits[0][arm]
            print(f"  {arm:12} {values.mean():.4f} [{values.min():.4f}, {values.max():.4f}]")
            continue
        means = np.array([one[arm].mean() for one in fits])
        error = means.std(ddof=1) / np.sqrt(len(means))
        limit = means.mean() + stats.t(len(means) - 1).ppf(0.95) * error
        print(
            f"  {arm:12} {means.mean():.4f} ± {error:.4f} [{limit:.4f}]"
            f" ({means.min():.4f} to {means.max():.4f})",
            flush=True,
        )


def exact_part() -> None:
    """Search errors on exact critical values, without a learning error."""
    print("Exact functions: mean worst loss [least, largest over 20 repeats of the directions]")
    for q in (2, 3, 4):
        for shape in ("inside", "two"):
            sigma = partial(scale, shape)
            show(f"{shape}, q = {q}", [losses(exact(sigma), sigma, q, REPEATS_EXACT)])
    for shift in (-0.15, -0.05, 0.05):
        sigma = partial(two_moved, shift)
        name = f"two, q = 3, maxima moved by {shift}"
        show(name, [losses(exact(sigma), sigma, 3, REPEATS_EXACT)])
    for width, q in ((0.12, 3), (0.06, 3), (0.12, 4)):
        sigma = partial(ridge, width)
        show(f"ridge of width {width}, q = {q}", [losses(exact(sigma), sigma, q, REPEATS_EXACT)])
    for shape in ("inside", "two"):
        sigma = partial(scale, shape)
        show(f"{shape}, q = 1", [losses(exact(sigma), sigma, 1)])


def learned_part(names: list[str]) -> None:
    """Search errors on learned critical values, "quantile"."""
    plans: dict[str, tuple[int, int, int, Any]] = {
        "trees": (3, 10_000, 5, boosting_quantile),
        "networks": (3, 10_000, 5, None),
        "q4": (4, 10_000, 5, None),
        "pairs": (2, 200_000, 3, None),
        "q1": (1, 20_000, 5, None),
    }
    for name in names:
        q, pairs, seeds, make = plans[name]
        learner = "boosted trees" if make else "networks"
        for shape in ("inside", "edge", "two") if name == "networks" else ("inside", "two"):
            start = time.process_time()
            sigma = partial(scale, shape)
            fits = []
            for seed in range(seeds):
                f = fit(shape, q, seed, pairs, make() if make else None)
                fits.append(losses(f, sigma, q))
            show(f"{learner}, {shape}, q = {q}, {pairs:,} pairs, {seeds} fits", fits)
            print(f"  {time.process_time() - start:.0f} s of CPU", flush=True)


def timing_part() -> None:
    """Seconds for the cutoffs of many θ on `two` at q = 3, one thread, the least of three."""
    case = Gaussian("two", 3)
    calibrator = case.fit("quantile", 0)
    for count in (100, 1000):
        theta = np.linspace(-4.5, 4.5, count)
        f = learned.cutoffs(case, calibrator, theta)
        f(np.zeros((count, 2, 3)))

        def grid(k: int, count: int = count, f: Objective = f) -> None:
            points = regular(k, 3)
            size = max(1, 2_000_000 // count)
            for i in range(0, len(points), size):
                largest(Counted(f, count, 3), points[i : i + size])

        def search(count: int = count, f: Objective = f) -> None:
            refine(f, 3, np.random.default_rng(0), count)

        calls: dict[str, Callable[[], None]] = {
            f"{k} per axis": partial(grid, k) for k in (9, 15, 25)
        }
        for name, call in {**calls, "refine 4": search}.items():
            seconds = []
            for _ in range(3):
                start = time.perf_counter()
                call()
                seconds.append(time.perf_counter() - start)
            print(f"Seconds for {count} θ, {name:12} {min(seconds):.2f}", flush=True)


def main() -> None:
    """Run one part."""
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("exact", "learned", "timing"))
    parser.add_argument("plans", nargs="*", default=["trees", "networks", "q4", "pairs", "q1"])
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    warnings.simplefilter("ignore", fab.CalibrationWarning)
    if arguments.part == "exact":
        exact_part()
    elif arguments.part == "learned":
        print('\nLearned functions, "quantile": mean worst loss ± SE over fits [upper 95% limit]')
        print("(least to largest fit)")
        learned_part(arguments.plans)
    else:
        print()
        timing_part()


if __name__ == "__main__":
    main()
