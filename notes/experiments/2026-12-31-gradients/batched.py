"""Later tests, outside the protocol: all ends in one batch, and every candidate checked (#111).

    python batched.py --pilot   # the observations of the pilot seeds, used to set up the solver
    python batched.py > batched.out

`trace.py` finds each end on its own with SLSQP and checks the membership of three candidates.
Here a quasi-Newton solver moves all ends of 20 observations together, with ∇f from PyTorch or
from forward differences of the public methods. The cases, seeds and starting draws are those of
`trace.py`. Its own solver then runs again with the membership of all candidates checked.
Costs are calls for each observation. Times are left out, since the machine was shared.
"""

import argparse
import trace  # the script beside this one, which hides the module of the standard library
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

import fabulous as fab

Floats = NDArray[np.float64]
Rows = NDArray[np.intp] | slice
ROUNDS = (1, 2, 3, 4, 5, 6)  # of the batched solver, one gradient for each end in a round
ITERATIONS = (3, 4, 5, 6, 8)  # of SLSQP with all candidates checked
# of the batched solver, in standard deviations of the draws: the longest step, and the shortest
# one that updates the Hessian, since over shorter ones the kinks of ĉ dominate the change of ∇f
REACH, SHORTEST = 1.0, 0.1
# the cost of a value with its gradient in values, from the times in trace.out
RATIOS = {"gaussian-2": 3.21, "noisy-2": 3.41, "gaussian-5": 3.67, "flow-5": 2.56}


@dataclass
class Observation:
    """What every method knows of one observation before its first call."""

    seed: list[int]
    x: Floats  # (1, p)
    draws: Floats  # (n, p)
    inside: Floats  # the draws in the set, (m, p)


def observations(
    case: trace.Case, calibrator: fab.Calibrator, number: int, replicates: range
) -> Iterator[Observation]:
    """The observations and draws of `trace.observe`, from the same seeds."""
    for i in replicates:
        seed = [111, 10 + number, i]
        rng = np.random.default_rng(seed)
        x = case.simulate(case.truths(1, rng), rng)
        draws = case.start(x, rng)
        yield Observation(
            seed, x, draws, draws[trace.Function(case, calibrator, x).value(draws) <= 0]
        )


class Batch:
    """f for one row of θ per end, with 2p ends for each observation and counts of the calls.

    Row i belongs to the observation ``x[i]``, and its solver works in z, θ = center + factor z,
    where the draws of that observation have mean 0 and covariance I.
    """

    def __init__(self, case: trace.Case, calibrator: fab.Calibrator, data: list[Observation]):
        p, ends = case.p, 2 * case.p
        self.case, self.calibrator, self.p = case, calibrator, p
        self.values = self.gradients = 0
        self.x = np.repeat(np.concatenate([d.x for d in data]), ends, axis=0)
        self.side = np.tile(np.concatenate([-np.eye(p), np.eye(p)]), (len(data), 1))
        self.center = np.repeat([d.draws.mean(axis=0) for d in data], ends, axis=0)
        factors = [np.linalg.cholesky(np.cov(d.draws, rowvar=False)) for d in data]
        self.factor = np.repeat(factors, ends, axis=0)
        self.step = trace.STEP * np.repeat([d.draws.std(axis=0) for d in data], ends, axis=0)
        # the farthest draw in the set on each side, and the draw in the set nearest the center
        first, middle = [], []
        for i, d in enumerate(data):
            own = slice(i * ends, (i + 1) * ends)
            first.append(d.inside[np.argmax(d.inside @ self.side[own].T, axis=0)])
            apart = np.square((d.inside - self.center[own][0]) / d.draws.std(axis=0)).sum(axis=1)
            middle.append(np.repeat(d.inside[[apart.argmin()]], ends, axis=0))
        self.first, self.middle = np.concatenate(first), np.concatenate(middle)

    def theta(self, z: Floats, rows: Rows = slice(None)) -> Floats:
        return self.center[rows] + np.einsum("nij,nj->ni", self.factor[rows], z)

    def white(self, theta: Floats) -> Floats:
        return np.linalg.solve(self.factor, (theta - self.center)[..., None])[..., 0]

    def value(self, theta: Floats, rows: Rows = slice(None)) -> Floats:
        """f at one θ for each of the rows through the public methods, (rows,)."""
        self.values += len(theta)
        t = self.case.statistic.paired(theta, self.x[rows])
        return np.asarray(t - self.calibrator.critical_values(theta, trace.LEVEL))

    def slope(self, theta: Floats, method: str) -> tuple[Floats, Floats]:
        """f and its gradient in z at one θ for each row, (rows,) and (rows, p)."""
        if method == "differences":
            f = self.value(theta)
            moved = theta[:, None] + self.step[:, None] * np.eye(self.p)  # (rows, p, p)
            all_rows = np.repeat(np.arange(len(theta)), self.p)
            f_moved = self.value(moved.reshape(-1, self.p), all_rows).reshape(-1, self.p)
            gradient = (f_moved - f[:, None]) / self.step
        else:
            self.gradients += len(theta)
            point = torch.from_numpy(theta.copy()).requires_grad_()
            t = self.case.tensor(point, torch.from_numpy(self.x))
            f_now = t - trace.critical_value(self.calibrator, point, "smooth" in method)
            (own,) = torch.autograd.grad(f_now.sum(), point)
            f, gradient = f_now.detach().numpy(), own.numpy()
        return f, np.einsum("ni,nij->nj", gradient, self.factor)


def solve(batch: Batch, method: str, rounds: int) -> Floats:
    """The farthest θⱼ found on each side of every observation, times the side, (rows,).

    Each round fits a quadratic to f, with a Hessian from BFGS updates, and moves to the tip of
    the ellipsoid where that quadratic is at most 0.
    """
    toward = np.einsum("ni,nij->nj", batch.side, batch.factor)
    z, middle = batch.white(batch.first), batch.white(batch.middle)
    depth = -batch.value(batch.middle)
    # the start is close to the boundary, so depth and distance give the first curvature
    scale = 2 * depth / np.square(z - middle).sum(axis=1)
    hessian = scale[:, None, None] * np.eye(batch.p)
    before: tuple[Floats, Floats] | None = None
    seen: list[tuple[Floats, Floats]] = []
    for _ in range(rounds):
        f, g = batch.slope(batch.theta(z), method)
        seen.append((z, f))
        if before is not None:
            s, y = z - before[0], g - before[1]
            hs = np.einsum("nij,nj->ni", hessian, s)
            bounds, sy = (hs * s).sum(axis=1), (y * s).sum(axis=1)
            # the second condition keeps the Hessian positive definite
            use = (np.linalg.norm(s, axis=1) > SHORTEST) & (sy > 0.05 * bounds)
            hessian[use] += (
                np.einsum("ni,nj->nij", y, y)[use] / sy[use, None, None]
                - np.einsum("ni,nj->nij", hs, hs)[use] / bounds[use, None, None]
            )
        before = z, g
        both = np.linalg.solve(hessian, np.stack([g, toward], axis=2))
        to_center, to_tip = -both[..., 0], both[..., 1]
        height = np.maximum(-0.5 * (g * to_center).sum(axis=1) - f, 0)
        far = np.sqrt(2 * height / (toward * to_tip).sum(axis=1))
        move = to_center + far[:, None] * to_tip
        length = np.linalg.norm(move, axis=1)
        z = z + move * np.minimum(1, REACH / np.maximum(length, 1e-12))[:, None]
    seen.append((z, batch.value(batch.theta(z))))
    # as in `trace.py`, points outside the set move toward the middle by the chord of f. The end
    # is the farthest candidate whose membership holds, checked from the farthest one on.
    candidates, known = [], []
    for k, (own, f) in enumerate(seen):
        share = depth / (depth + np.maximum(f, 0))
        candidates.append(middle + share[:, None] * (own - middle))
        known.append((f <= 0) & (method == "differences" or k == rounds))  # by public methods
    points, sure = np.stack(candidates), np.stack(known)  # (rounds + 1, rows, p) and without p
    order = np.argsort(-(points * toward).sum(axis=2), axis=0)
    ends, left = (batch.first * batch.side).sum(axis=1), np.arange(len(z))
    for best in order:
        at = best[left]
        theta = batch.theta(points[at, left], left)
        holds = sure[at, left]
        unsure = np.flatnonzero(~holds)
        if len(unsure):
            holds[unsure] = batch.value(theta[unsure], left[unsure]) <= 0
        found = (theta * batch.side[left]).sum(axis=1)
        ends[left[holds]] = np.maximum(ends[left], found)[holds]
        left = left[~holds]
        if not len(left):
            break
    return ends


def table(rows: list[tuple[str, int, float, float, Floats]], ratio: float, n: int) -> None:
    """Print the error and the calls of every setting. The reference is the farthest end found."""
    reference = np.max([found for *_, found in rows], axis=0).reshape(n, 2, -1)
    length = reference.sum(axis=1, keepdims=True)  # the lower ends have the sign turned
    done = set()
    print(
        "  ends                   setting  mean short ± se     >1%  largest"
        "   values  gradients  calls"
    )
    for method, setting, values, gradients, found in rows:
        errors = ((reference - found.reshape(n, 2, -1)) / length).reshape(n, -1)
        means = errors.mean(axis=1)
        tail = (errors > trace.TAIL).mean()
        reached = means.mean() <= trace.SHORT and tail <= 0.01 and method not in done
        if reached:
            done.add(method)
        # a value at a point with a gradient is part of that gradient's cost
        print(
            f"  {method:24} {setting:3d}  {means.mean():.5f} ± {means.std(ddof=1) / n**0.5:.5f}"
            f"  {tail:6.4f}  {errors.max():.4f}  {values / n:7.1f}  {gradients / n:7.1f}"
            f"  {(values + ratio * gradients) / n:7.1f}{'  <- reaches it' if reached else ''}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    pilot = parser.parse_args().pilot
    warnings.simplefilter("ignore", fab.CalibrationWarning)
    replicates = range(900, 905) if pilot else range(trace.OBSERVATIONS)
    n = len(replicates)
    makes = (
        lambda: trace.gaussian(2),
        trace.noisy,
        lambda: trace.gaussian(5),
        lambda: trace.flow(5),
    )
    for number, make in enumerate(makes):
        case = make()
        calibrator, _ = trace.fit(case)
        data = list(observations(case, calibrator, number, replicates))
        rows: list[tuple[str, int, float, float, Floats]] = []
        for method in trace.SLOPES:
            for rounds in ROUNDS:
                batch = Batch(case, calibrator, data)
                found = solve(batch, method, rounds)
                rows.append((f"batch, {method}", rounds, batch.values, batch.gradients, found))
        # SLSQP counts a value at each point, so a gradient there costs the ratio less one
        ratio = RATIOS[case.name]
        for method in trace.SLOPES:
            for iterations in ITERATIONS:
                ends, values, gradients = [], 0, 0.0
                for d in data:
                    f = trace.Function(case, calibrator, d.x, step=trace.STEP * d.draws.std(axis=0))
                    own = trace.ends_by_gradient(f, method, d.draws, d.inside, iterations, None)
                    ends.append((own * [-1, 1]).T.ravel())
                    values, gradients = values + f.values, gradients + f.gradients
                rows.append(
                    (
                        f"SLSQP, {method}",
                        iterations,
                        values - gradients,
                        gradients,
                        np.concatenate(ends),
                    )
                )
        ends, values = [], 0
        for d in data:  # the reference search of `trace.py`
            f = trace.Function(case, calibrator, d.x)
            own = trace.sets.extremes(
                lambda theta, f=f: f.value(theta) <= 0,
                d.inside,
                np.random.default_rng([*d.seed, 60, 4]),
                60,
                4,
            )
            ends.append((own * [-1, 1]).T.ravel())
            values += f.values
        rows.append(("reference search", 60, values, 0, np.concatenate(ends)))
        print(f"\n{case.name}: {n} observations, {2 * case.p * n} ends")
        table(rows, ratio, n)


if __name__ == "__main__":
    main()
