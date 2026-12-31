"""Issue #109: the critical values of refits and the binomial standard errors.

README.md gives the design. Each job is one case, size and seed, and writes one file of arrays to
raw/. Jobs already there are skipped.

Run from the repository root:
OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file> --sizes 2000 --seconds 500
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from batched import Networks, train
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from fabulous.calibration._misfit import Misfit
from fabulous.calibration._quantile import NormalScores
from tests import exact_coverage as ec

FloatArray = npt.NDArray[np.float64]
RAW = Path(__file__).parent / "raw"
SMOOTH, HARD = ("gaussian", "heteroscedastic", "heteroscedastic_2d"), ("scale", "step")
SETS = {**dict.fromkeys(SMOOTH, 8), **dict.fromkeys(HARD, 5)}  # with both estimates
PLAIN = 24  # with the plain fit
REFITS, RESEEDED, GROUP = 16, 4, 6
LEVELS = ec.LEVELS
ALPHA = 1 - LEVELS


def cutoffs(maps: list[NormalScores], scores: FloatArray) -> FloatArray:
    """The critical values of fits at the levels, each sorted over the levels as the package does.

    Args:
        maps: the map to normal scores of each of F fits.
        scores: the fitted scores, shape (F · 3, m), the three levels of a fit together.

    Returns:
        ĉ in units of the statistic, shape (F, m, 3).
    """
    values = scores.reshape(len(maps), len(LEVELS), -1)
    return np.stack(
        [np.sort(own.inverse(z).T, axis=1) for own, z in zip(maps, values, strict=True)]
    )


def fit_all(pairs: list[tuple[FloatArray, FloatArray]], seeds: FloatArray) -> list[Networks]:
    """The three levels of each fit, trained in groups; seeds has shape (F, 3)."""
    theta = np.repeat(np.stack([own for own, _ in pairs]), len(LEVELS), axis=0)
    z = np.repeat(np.stack([own for _, own in pairs]), len(LEVELS), axis=0)
    levels, flat = np.tile(LEVELS, len(pairs)), np.asarray(seeds, np.int64).ravel()
    return [
        train(theta[i : i + GROUP], z[i : i + GROUP], levels[i : i + GROUP], flat[i : i + GROUP])
        for i in range(0, len(z), GROUP)
    ]


def predict(groups: list[Networks], theta: FloatArray) -> FloatArray:
    return np.concatenate([group.predict(theta) for group in groups])


def inverse_density(residuals: FloatArray, near: npt.NDArray[np.intp]) -> FloatArray:
    # 1/f of the scores at the fit, (m, 3), from the residuals (n, 3) of the pairs near (m, k)
    q, normal = LEVELS, stats.norm
    density = normal.pdf(normal.ppf(q)) ** 2
    h = near.shape[1] ** (-1 / 3) * normal.ppf(0.975) ** (2 / 3)
    h = h * (1.5 * density / (2 * normal.ppf(q) ** 2 + 1)) ** (1 / 3)
    h = np.minimum(h, ALPHA / 2)
    columns = []
    for j in range(len(q)):
        low, high = np.quantile(residuals[near, j], [q[j] - h[j], q[j] + h[j]], axis=1)
        columns.append((high - low) / (2 * h[j]))
    return np.column_stack(columns)


def window(theta: FloatArray, z: FloatArray, rng: np.random.Generator) -> FloatArray:
    # the k, at each level, whose nearest-neighbor quantile predicts a left-out score best
    n = len(z)
    centers = rng.choice(n, min(n, 2_000), replace=False)
    sizes = [25 * 2**i for i in range(20) if 25 * 2**i <= n / 2]
    near = (
        NearestNeighbors(n_neighbors=sizes[-1] + 1)
        .fit(theta)
        .kneighbors(theta[centers], return_distance=False)
    )
    others = near[near != centers[:, None]].reshape(len(centers), -1)[:, : sizes[-1]]
    losses = []
    for size in sizes:
        errors = z[centers, None] - np.quantile(z[others[:, :size]], LEVELS, axis=1).T
        losses.append(np.maximum(LEVELS * errors, (LEVELS - 1) * errors).mean(axis=0))
    return np.array(sizes, np.float64)[np.argmin(losses, axis=0)]


def leverage(plain: Networks, theta: FloatArray, points: FloatArray) -> FloatArray:
    # m(θ) = 1/leverage in the last layer's features, (m, 3)
    columns = []
    for features, at in zip(plain.features(theta), plain.features(points), strict=True):
        design = np.column_stack([features.numpy(), np.ones(len(theta))])
        rows = np.column_stack([at.numpy(), np.ones(len(points))])
        _, singular, axes = np.linalg.svd(design, full_matrices=False)
        kept = singular > singular[0] * max(design.shape) * np.finfo(np.float64).eps
        columns.append(1 / (((rows @ axes[kept].T) / singular[kept]) ** 2).sum(axis=1))
    return np.column_stack(columns)


def misfit(theta: FloatArray, t: FloatArray, cut: FloatArray, points: FloatArray, seed: list[int]):
    # whether the check of fit warns on the cutoffs (n, 3), and which grid θ its flagged
    # neighborhoods hold
    found = Misfit.from_pairs(theta, t[:, None] > cut, LEVELS, np.random.default_rng(seed))
    inside = np.zeros(len(points), dtype=bool)
    for bounds in found.ranges:
        inside |= ((points >= bounds[:, 0]) & (points <= bounds[:, 1])).all(axis=1)
    return bool(found.excess.any()), inside


def job(name: str, n: int, s: int) -> dict[str, np.ndarray]:
    model, statistic_name, grid = ec.example(name)
    statistic = model.statistic(statistic_name)
    theta, x, rng = ec.simulate(model, n, s)
    statistic_rng, fit_rng = rng.spawn(2)  # as Calibrator.fit does
    t = statistic.paired(theta, x, rng=statistic_rng)
    own = NormalScores(t)
    z = own.forward(t)
    plain_seeds = fit_rng.integers(2**31 - 1, size=3)
    start = time.process_time()
    plain = fit_all([(theta, z)], plain_seeds)
    result = {"plain": cutoffs([own], predict(plain, grid))[0]}
    result["seconds_plain"] = np.array(time.process_time() - start)
    if s >= SETS[name]:
        return result

    fresh = np.random.default_rng([109, n, s])
    pairs, maps = [], []
    start = time.process_time()
    for _ in range(REFITS):
        rows = fresh.integers(n, size=n)
        maps.append(NormalScores(t[rows]))
        pairs.append((theta[rows], maps[-1].forward(t[rows])))
    refits = fit_all(pairs, fresh.integers(2**31 - 1, size=(REFITS, 3)))
    result["refits"] = cutoffs(maps, predict(refits, grid))
    result["seconds_refits"] = np.array(time.process_time() - start)
    reseeded = fit_all([(theta, z)] * RESEEDED, fresh.integers(2**31 - 1, size=(RESEEDED, 3)))
    result["reseeded"] = cutoffs([own] * RESEEDED, predict(reseeded, grid))

    # the binomial standard errors
    placebo = fit_all([(theta, fresh.standard_normal(n))], fresh.integers(2**31 - 1, size=3))
    z_q = stats.norm.ppf(LEVELS)
    errors = ((predict(placebo, theta).T - z_q) ** 2).mean(axis=0)
    result["m_placebo"] = 1 / np.mean(errors * stats.norm.pdf(z_q) ** 2 / (LEVELS * ALPHA))
    start = time.process_time()
    result["m_leverage"] = leverage(plain[0], theta, grid)
    result["m_window"] = window(StandardScaler().fit_transform(theta), z, fresh)
    scaler = StandardScaler().fit(theta)
    near = NearestNeighbors(n_neighbors=max(200, n // 10)).fit(scaler.transform(theta))
    near = near.kneighbors(scaler.transform(grid), return_distance=False)
    result["inverse_density"] = inverse_density(z[:, None] - predict(plain, theta).T, near)
    result["seconds_binomial"] = np.array(time.process_time() - start)
    score = predict(plain, grid).T
    for key in ("placebo", "leverage", "window"):
        se = np.sqrt(LEVELS * ALPHA / result[f"m_{key}"]) * result["inverse_density"]
        result[f"se_{key}"] = (own.inverse(score + se) - own.inverse(score - se)) / 2

    at_pairs = cutoffs([own], predict(plain, theta))[0]
    se = cutoffs(maps, predict(refits, theta)).std(axis=0, ddof=1)
    for key, cut in (("plain", at_pairs), ("raised", at_pairs + 1.645 * se)):
        warned, inside = misfit(theta, t, cut, grid, [109, n, s])
        result[f"warned_{key}"], result[f"flagged_{key}"] = np.array(warned), inside
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=[*SMOOTH, *HARD])
    parser.add_argument("--sizes", nargs="+", type=int, default=[2_000, 10_000])
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=PLAIN - 1)
    parser.add_argument("--seconds", type=float, default=300, help="start no job after this")
    args = parser.parse_args()
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    RAW.mkdir(exist_ok=True)
    began = time.time()
    for s in range(args.first, args.last + 1):
        for n in args.sizes:
            for name in args.names:
                path = RAW / f"{name}-{n}-{s}.npz"
                if path.exists():
                    continue
                if time.time() - began > args.seconds:
                    print("stopped at the time limit")
                    return
                start = time.process_time()
                result = job(name, n, s)
                result["seconds"] = np.array(time.process_time() - start)
                np.savez_compressed(path, **result)
                print(name, n, s, f"{result['seconds']:.0f} s", flush=True)
    print("all jobs done")


if __name__ == "__main__":
    main()
