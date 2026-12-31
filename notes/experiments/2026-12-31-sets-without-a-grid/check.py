"""Known answers for the problems and the methods of the experiment (#106), on seeds of its own."""

import math

import cases
import numpy as np
import sets

import fabulous as fab


def main() -> None:
    """Compare membership with the package, and volumes and intervals with large samples."""
    rng = np.random.default_rng([106, 900])
    for prior_scale in (1.0, 2.0):
        model = fab.examples.GaussianMean(5, prior_scale=prior_scale)
        case = cases.Gaussian(5, prior_scale=prior_scale)
        x = rng.standard_normal((1, 5)) * 3
        theta = model.posterior.mean(x) + 1.5 * rng.standard_normal((200_000, 5))
        exact = model.evaluate(theta, np.repeat(x, len(theta), 0)) <= model.critical_value(
            theta, cases.LEVEL
        )
        c = case.k * x[0]
        ours = case._inside(np.square(theta - c).sum(axis=1), np.square(theta).sum(axis=1))
        nc = (1 - case.k) ** 2 * np.square(theta).sum(axis=1) / case.k**2
        error = case.k * case.quantile(np.sqrt(1 + nc)) - model.critical_value(theta, cases.LEVEL)
        print(
            f"prior scale {prior_scale}: {np.sum(exact != ours)} of {len(theta)} memberships "
            f"differ from the package, largest error of a critical value {np.abs(error).max():.1e}"
        )
    for name, make in cases.CASES.items():
        problem = make().problem(rng, 2_000)
        if problem.volume == 0:
            print(f"{name}: empty")
            continue
        p = len(problem.theta)
        # a sample of the box of the exact intervals, a little wider
        box = problem.interval
        width = np.ptp(box, axis=1)
        points = box[:, 0] - 0.05 * width + 1.1 * width * rng.random((2_000_000, p))
        share = problem.member(points)
        size = np.prod(1.1 * width)
        error = math.sqrt(share.mean() * (1 - share.mean()) / len(points)) * size
        member = sets.Member(problem.member)
        ends = sets.extremes(member, points[share][:20_000], rng, rounds=60, scale=5)
        gap = np.abs(ends - box) / width[:, None]
        print(
            f"{name}: volume {problem.volume:.5g}, sampled {share.mean() * size:.5g} "
            f"± {error:.2g}, largest gap of an end to a long search {gap.max():.1e} of the length"
        )


if __name__ == "__main__":
    main()
