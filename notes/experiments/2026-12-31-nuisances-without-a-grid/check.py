"""Checks of the cases, the learned functions and the searches against known answers."""

import warnings

import learned
import numpy as np
from cases import LEVEL, Counts, Gaussian, scale
from scipy import stats
from search import Counted, largest, poll, regular, sobol

import fabulous as fab


def main() -> None:
    """Print one line per check. An assertion stops at the first failure."""
    warnings.simplefilter("ignore", fab.CalibrationWarning)
    rng = np.random.default_rng(7)

    # the least favorable ν against a dense grid
    for shape in ("inside", "edge", "two"):
        case = Gaussian(shape, 2)
        theta = case.thetas()
        nu = 2 * regular(401, 2) - 1
        dense = [scale(shape, np.full(len(nu), value), nu).max() for value in theta]
        sigma = case.least_favorable(theta)[1]
        assert np.all(sigma >= dense) and np.allclose(sigma, dense, atol=1e-4)
    print("least favorable ν: agrees with a grid of 401² points to 1e-4 in σ")

    # exact coverage against simulation through the package
    case = Gaussian("two", 2)
    joint = case.fit("quantile", 900)
    points = 2 * regular(9, 2) - 1
    seeded = np.random.default_rng([110, 3, 2, 900])
    parameters = np.column_stack(
        [seeded.uniform(-5, 5, 10_000), seeded.uniform(-1, 1, (10_000, 2))]
    )
    t = (scale("two", parameters[:, 0], parameters[:, 1:]) * seeded.standard_normal(10_000)) ** 2
    package = fab.Calibrator(
        fab.Statistic(lambda theta, x: ((x - theta) ** 2)[:, 0]),
        levels=LEVEL,
        nuisance_grid=points,
        random_state=seeded,
    ).fit_statistics(parameters, t)
    theta = case.thetas()
    ours = largest(Counted(learned.cutoffs(case, joint, theta), 21, 2), regular(9, 2))[0]
    np.testing.assert_allclose(ours, package.critical_values(theta[:, None]), rtol=1e-12)
    print("grid of 9 per axis: the cutoffs are those of the package's Calibrator")
    sigma = case.least_favorable(theta)[1]
    x = theta + sigma * rng.standard_normal((40_000, 21))
    inside = package.contains(np.tile(theta, 40_000)[:, None], x.reshape(-1, 1))
    simulated = inside.reshape(x.shape).mean(axis=0)
    z = (simulated - case.coverage(theta, ours)) / np.sqrt(0.09 / 40_000)
    assert np.abs(z).max() < 4
    print(f"exact coverage: largest |z| against 40,000 simulations {np.abs(z).max():.1f} of 21")

    # p̂ > α where the statistic is below the cutoff, at every ν and for the maximum
    survival = case.fit("pvalue", 900)
    nu = np.broadcast_to(regular(9, 2), (21, 81, 2))
    cutoffs = learned.cutoffs(case, survival, theta)(nu)
    for factor, accepted in ((1 - 1e-6, True), (1 + 1e-6, False)):
        read = factor * cutoffs.max(axis=1)
        p = learned.pvalues(case, survival, theta, read)(nu).max(axis=1)
        assert np.all((p > 1 - LEVEL) == accepted)
    print('"pvalue": the largest p̂ exceeds α just below the largest cutoff, and not above it')

    # gradients against central differences
    for calibrator in (joint, survival):
        f, slope = (g(case, calibrator, theta) for g in (learned.cutoffs, learned.gradient))
        nu = rng.uniform(0.1, 0.9, (21, 50, 2))
        steps = 1e-6 * np.eye(2)
        central = np.stack([f(nu + step) - f(nu - step) for step in steps], axis=-1)
        ours = slope(nu)
        size = np.linalg.norm(ours, axis=-1) * np.linalg.norm(central, axis=-1)
        cosine = (ours * central).sum(axis=-1)[size > 0] / size[size > 0]
        print(f"gradient: median cosine with central differences {np.median(cosine):.8f}")
        assert np.median(cosine) > 0.9999

    # the search on functions with known maxima, inside and at a corner
    for center in (0.37, 1.2):
        f = Counted(lambda nu, c=center: -np.sum((nu - c) ** 2, axis=-1), 50, 3)
        start = sobol(128, 3, rng, 0.1)
        value, nu = poll(f, start, 625, rng, starts=4, half=0.2)
        error = np.abs(nu - min(center, 1)).max()
        print(f"search on a quadratic with center {center}: largest error in ν {error:.1e}")
        assert (
            f.calls <= 625 and error < 0.02 and np.all(value <= -3 * (center - min(center, 1)) ** 2)
        )

    # OnOff: the exact coverage of exact cutoffs is at least the level at every θ
    counts = Counts()
    covered = counts.coverage(counts.thetas(), counts.exact(counts.thetas()))
    assert covered.min() >= LEVEL
    print(f"onoff: exact cutoffs have a least coverage of {covered.min():.3f}")
    assert np.isclose(stats.chi2(1).cdf(case.exact(theta) / sigma**2), LEVEL).all()


if __name__ == "__main__":
    main()
