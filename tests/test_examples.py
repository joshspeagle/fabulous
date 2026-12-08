import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

import fabulous as fab
from fabulous.examples import Counting, GaussianMean, Heteroscedastic, OnOff


def test_gaussian_posterior_equals_prior_times_likelihood_normalized_numerically():
    model = GaussianMean(1, sigma=0.7, prior_scale=1.3)
    x = np.array([[1.9]])
    theta = np.linspace(-8, 8, 4001)[:, None]
    unnormalized = stats.norm(0, 1.3).pdf(theta[:, 0]) * stats.norm(theta[:, 0], 0.7).pdf(1.9)
    density = unnormalized / integrate.trapezoid(unnormalized, theta[:, 0])
    exact = np.exp(model.posterior.log_prob(theta, np.repeat(x, len(theta), axis=0)))
    # the trapezoid rule on a Gaussian that vanishes at the ends is accurate to rounding;
    # an error in the conjugate mean or variance shows as a relative error above 1e-3
    np.testing.assert_allclose(exact, density, rtol=1e-6, atol=1e-12)


def test_gaussian_posterior_draws_have_the_posterior_mean_and_variance():
    model = GaussianMean(2, sigma=1.0, prior_scale=1.0)
    draws = model.posterior.sample(200_000, np.array([[2.0, -4.0]]), rng=0)[0]
    # mean kx = (1, -2), variance kσ² = 0.5; five standard errors of the mean, and about six
    # of the sample variance, whose relative standard error is √(2/N) = 0.0032
    np.testing.assert_allclose(draws.mean(axis=0), [1.0, -2.0], atol=5 * np.sqrt(0.5 / 200_000))
    np.testing.assert_allclose(draws.var(axis=0), [0.5, 0.5], rtol=0.02)


@pytest.mark.parametrize("statistic", ["waldo", "log_posterior"])
def test_gaussian_statistics_at_the_prior_mean_follow_a_scaled_central_chi_square(statistic):
    # at θ = 0 the noncentrality vanishes: Λ = loc + scale · χ²_p with k = 0.8
    model = GaussianMean(3, sigma=1.0, prior_scale=2.0)
    loc = 0.0 if statistic == "waldo" else 1.5 * np.log(2 * np.pi * 0.8)
    scale = 0.8 if statistic == "waldo" else 0.4
    expected = loc + scale * stats.chi2(3).ppf(0.9)
    got = model.critical_value(np.zeros((1, 3)), 0.9, statistic=statistic)
    np.testing.assert_allclose(got, [expected], rtol=1e-12)


def test_heteroscedastic_quadrature_matches_adaptive_integration():
    model = Heteroscedastic(2)
    theta = np.array([[3.0, -1.0], [-4.5, 0.2], [0.0, 2.0]])
    t = np.array([2.0, 5.0, 0.3])
    weights = (0.3 + 0.2 * np.abs(theta)) ** 2
    reference = [
        integrate.quad(
            lambda z, w=w, s=s: stats.norm.pdf(z) * stats.chi2(1).cdf((s - w[0] * z**2) / w[1]),
            -np.sqrt(s / w[0]),
            np.sqrt(s / w[0]),
            epsabs=1e-14,
        )[0]
        for w, s in zip(weights, t, strict=True)
    ]
    # the quadrature's stated accuracy is about 1e-13; the reference's is 1e-14
    np.testing.assert_allclose(model.law(theta).cdf(t), reference, atol=1e-12)


def test_heteroscedastic_law_with_equal_weights_is_a_scaled_chi_square():
    model = Heteroscedastic(2)
    theta = np.array([[1.0, -1.0], [2.5, 2.5]])
    scale = (0.3 + 0.2 * np.abs(theta[:, 0])) ** 2
    expected = scale * stats.chi2(2).ppf(0.95)
    # the solver stops at a relative step of 1e-12, with the cdf accurate to about 1e-13
    np.testing.assert_allclose(model.critical_value(theta, 0.95), expected, rtol=1e-10)


def test_heteroscedastic_p_values_keep_their_relative_precision_in_the_far_tail():
    # equal weights make the law a scaled χ²₂, whose tail is exact; 1 − cdf would lose
    # every digit here and could go negative
    model = Heteroscedastic(2)
    theta = np.array([[1.0, -1.0], [2.5, 2.5]])
    scale = (0.3 + 0.2 * np.abs(theta[:, 0])) ** 2
    t = scale * 90.0  # p-values near 3e-20
    np.testing.assert_allclose(model.law(theta).sf(t), stats.chi2(2).sf(90.0), rtol=1e-9)


@pytest.mark.parametrize(
    ("background", "count", "interval"),
    [
        (0.0, 0, (0.00, 2.44)),
        (0.0, 1, (0.11, 4.36)),
        (0.0, 2, (0.53, 5.91)),
        (0.0, 3, (1.10, 7.42)),
        (3.0, 1, (0.00, 1.88)),
        (3.0, 2, (0.00, 3.04)),
        (3.0, 3, (0.00, 4.42)),
    ],
)
def test_counting_sets_reproduce_the_feldman_cousins_intervals(background, count, interval):
    # Feldman and Cousins (1998), the 90% intervals for a Poisson signal with known
    # background, rounded to 0.01. Entries they lengthened by hand to keep the upper limit
    # non-increasing in the background (such as n = 0, b = 3) are not Neyman sets of the
    # statistic and are left out.
    model = Counting(signal=1.0, background=background, theta_max=10.0)
    grid = fab.Grid.regular([0, 10], n=10_001, support=[0, np.inf])
    inside = model.confidence_sets(grid, [[float(count)]], 0.9).points(0, 0.9)
    lower, upper = inside.min(), inside.max()
    np.testing.assert_allclose([lower, upper], interval, atol=0.005 + 1e-3)


def test_counting_critical_value_is_the_smallest_support_point_reaching_the_level():
    model = Counting()
    theta = np.array([[0.0], [0.3], [2.0], [5.0]])
    law = model.law(theta)
    cutoff = law.ppf(0.9)
    assert np.isin(cutoff, law.support).all()
    assert (law.cdf(cutoff) >= 0.9).all()
    below = np.nextafter(cutoff, -np.inf)
    assert (law.cdf(below) < 0.9).all()
    np.testing.assert_allclose(law.sf(cutoff) + law.cdf(below), 1.0)


def test_onoff_profile_likelihood_ratio_matches_numerical_maximization():
    # the closed-form ν̂(θ) and global maximum against bounded numerical optimization,
    # including the boundaries: no counts, no control count, no signal count, θ = 0
    model = OnOff(tau=1.7)
    rng = np.random.default_rng(0)
    x = model.simulate(model.prior.sample(20, rng=rng), rng=rng)
    x[:3] = [[0.0, 0.0], [5.0, 0.0], [0.0, 9.0]]
    theta = rng.uniform(0, 5, (20, 1))
    theta[3] = 0.0

    def log_likelihood(n, m, theta, nu):
        on = nu * model.background + theta * model.signal
        off = nu * model.tau * model.background
        return special.xlogy(n, on) - on + special.xlogy(m, off) - off

    expected = []
    for (n, m), (value,) in zip(x, theta, strict=True):
        profiled = optimize.minimize_scalar(
            lambda nu, n, m, value: -log_likelihood(n, m, value, nu),
            args=(n, m, value),
            bounds=(1e-12, 20),
            method="bounded",
            options={"xatol": 1e-12},
        )
        best = optimize.minimize(
            lambda v, n, m: -log_likelihood(n, m, max(v[0], 0), max(v[1], 1e-12)),
            [
                max((n - m / model.tau) / model.signal, 0),
                max(m / (model.tau * model.background), 1e-3),
            ],
            args=(n, m),
            method="Nelder-Mead",
            options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20_000},
        )
        expected.append(2 * (profiled.fun - best.fun))
    # the optimizers' tolerances bound the reference's error near 1e-9
    np.testing.assert_allclose(model.evaluate(theta, x), expected, atol=1e-7)


@pytest.mark.parametrize("statistic", ["profile_likelihood_ratio", "fixed_background"])
def test_onoff_critical_value_is_the_largest_exact_cutoff_over_the_nuisance_grid(statistic):
    model, theta, nu = OnOff(), np.array([[0.25], [2.0]]), np.array([[0.6], [1.0], [1.4]])
    levels = [0.68, 0.9]
    each = np.stack(
        [
            model.law(np.hstack([theta, np.full_like(theta, value)]), statistic=statistic).ppf(
                levels
            )
            for value in nu[:, 0]
        ]
    )  # (g, n, k)
    np.testing.assert_array_equal(
        model.critical_value(theta, levels, nuisance_grid=nu, statistic=statistic),
        each.max(axis=0),
    )


def test_priors_draw_through_grid_sample_and_have_the_right_log_density():
    gaussian = GaussianMean(2, prior_scale=3.0).prior
    points = fab.Grid.sample(gaussian, 5, rng=0).points
    expected = stats.multivariate_normal(np.zeros(2), 9.0 * np.eye(2)).logpdf(points)
    np.testing.assert_allclose(gaussian.log_prob(points), expected)
    uniform = Counting(theta_max=4.0).prior
    inside = fab.Grid.sample(uniform, 100, rng=0).points
    assert ((inside >= 0) & (inside <= 4)).all()
    np.testing.assert_allclose(uniform.log_prob([[2.0], [5.0]]), [-np.log(4.0), -np.inf])


@pytest.mark.parametrize(
    "model", [GaussianMean(2), Heteroscedastic(1), Heteroscedastic(2), Counting()]
)
def test_an_infinite_cutoff_has_probability_one_below_and_zero_above(model):
    # a calibrator's cutoff is +inf where it accepts every value (regression: the 2-D
    # quadrature gave NaN)
    law = model.law(model.prior.sample(3, rng=0))
    # Counting truncates its law where the Poisson tail is below 1e-15 (its docstring)
    np.testing.assert_allclose(law.cdf(np.full(3, np.inf)), np.ones(3), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(law.sf(np.full(3, np.inf)), np.zeros(3))


@pytest.mark.parametrize(
    "model", [GaussianMean(2), Heteroscedastic(1), Heteroscedastic(2), Counting()]
)
@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # 30 sampled points, by design
def test_several_levels_give_the_columns_of_single_levels(model):
    theta = model.prior.sample(5, rng=0)
    together = model.critical_value(theta, [0.68, 0.95])
    for column, level in enumerate([0.68, 0.95]):
        np.testing.assert_array_equal(together[:, column], model.critical_value(theta, level))
    x = model.simulate(theta, rng=1)
    grid = fab.Grid(model.prior.sample(30, rng=2))
    sets = model.confidence_sets(grid, x, [0.68, 0.95]).mask
    assert sets.shape == (5, 2, 30)
    np.testing.assert_array_equal(sets[:, 1], model.confidence_sets(grid, x, 0.95).mask[:, 0])
    assert (sets[:, 0] <= sets[:, 1]).all()


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a coarse grid, by design
def test_confidence_sets_leave_the_callers_levels_writeable():
    levels = np.array([0.68, 0.9])
    sets = Counting().confidence_sets(fab.Grid.regular([0, 5], 51), [[2.0]], levels)
    assert levels.flags.writeable
    assert sets.levels is not levels


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a 9 by 9 grid, by design
def test_confidence_sets_equal_the_paired_comparison_whatever_the_block_size(monkeypatch):
    from fabulous import examples

    model = GaussianMean(2)
    x = model.simulate(np.zeros((7, 2)), rng=0)
    grid = fab.Grid.regular([[-3, 3], [-3, 3]], n=9)
    expected = model.confidence_sets(grid, x, 0.9).mask[:, 0]
    monkeypatch.setattr(examples, "_BLOCK", 100)  # blocks of one observation
    np.testing.assert_array_equal(model.confidence_sets(grid, x, 0.9).mask[:, 0], expected)
    pairs = model.evaluate(np.tile(grid.points, (7, 1)), np.repeat(x, len(grid), axis=0))
    cutoffs = model.critical_value(grid.points, 0.9)
    np.testing.assert_array_equal(expected, pairs.reshape(7, -1) <= cutoffs)


def test_the_waldo_statistic_uses_the_posterior_moments():
    model = GaussianMean(2, prior_scale=1.5)
    x = model.simulate(np.ones((4, 2)), rng=0)
    theta = model.prior.sample(4, rng=1)
    mean, variance = model.posterior.mean(x), model.posterior.cov(x)
    expected = (((mean - theta) ** 2) / variance).sum(axis=1)
    np.testing.assert_allclose(model.evaluate(theta, x, statistic="waldo"), expected)


def test_the_misspecified_posterior_is_shifted_and_widened():
    model = GaussianMean(1, prior_scale=1.0)  # posterior variance 0.5
    wrong = model.misspecified_posterior(shift=1.0, widen=2.0)
    x = np.array([[2.0]])
    np.testing.assert_allclose(wrong.mean(x), model.posterior.mean(x) + np.sqrt(0.5))
    np.testing.assert_allclose(wrong.cov(x), 4 * model.posterior.cov(x))


@pytest.mark.parametrize(
    ("model", "name", "theta", "x", "discrete"),
    [
        (GaussianMean(1), "log_posterior", [[0.5]], [[1.0]], False),
        (Heteroscedastic(1), None, [[0.5]], [[1.0]], False),
        (Counting(), None, [[1.0]], [[3.0]], True),
        (OnOff(), "fixed_background", [[1.0]], [[60.0, 50.0]], True),
    ],
)
def test_an_example_statistic_evaluates_the_named_statistic(model, name, theta, x, discrete):
    statistic = model.statistic(name)
    assert statistic.discrete is discrete
    np.testing.assert_array_equal(
        statistic.paired(theta, x), model.evaluate(theta, x, statistic=name)
    )


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda: GaussianMean(2).critical_value([[0.0]], 0.9), ValueError, "shape"),
        (lambda: GaussianMean(1).critical_value([[0.0]], 1.0), ValueError, "level"),
        (lambda: GaussianMean(1).critical_value([[0.0]], 0.9, statistic="x"), ValueError, "one of"),
        (lambda: Heteroscedastic(3), ValueError, "dim must be 1 or 2"),
        (lambda: Counting(signal=0.0), ValueError, "signal"),
        (lambda: Counting().simulate([[-1.0]]), ValueError, "nonnegative"),
        (lambda: Counting().evaluate([[1.0]], [[0.5]]), ValueError, "integer counts"),
        (lambda: GaussianMean(2).evaluate(np.zeros((2, 2)), [[1.0], [2.0]]), ValueError, "x must"),
        (lambda: GaussianMean(2).evaluate([[0.0, 0.0]], [[np.nan, 0.0]]), ValueError, "finite"),
        (lambda: GaussianMean(2).prior.log_prob([[0.0]]), ValueError, "theta must"),
        (lambda: GaussianMean(1).misspecified_posterior(shift=np.nan), ValueError, "shift"),
        (lambda: Heteroscedastic(True), TypeError, "dim"),
        (lambda: Counting().critical_value([[1.0]], []), ValueError, "level"),
        (lambda: GaussianMean(1).evaluate([[0.0], [1.0]], [[0.0]]), ValueError, "same number"),
        (lambda: OnOff(nuisance_range=(1.4, 0.6)), ValueError, "increasing"),
        (lambda: OnOff(nuisance_range=1.0), ValueError, "a pair"),
        (lambda: OnOff().simulate([[1.0, 0.0]]), ValueError, "ν > 0"),
        (lambda: OnOff().evaluate([[-1.0]], [[1.0, 2.0]]), ValueError, "nonnegative"),
        (lambda: OnOff().evaluate([[1.0]], [[1.5, 2.0]]), ValueError, "integer counts"),
        (lambda: OnOff().law([[1.0]]), ValueError, "parameters must"),
        (
            lambda: OnOff().critical_value([[1.0]], 0.9, nuisance_grid=[[1.0, 1.0]]),
            ValueError,
            r"shape \(g, 1\)",
        ),
        (
            lambda: OnOff().critical_value([[1.0]], 0.9, nuisance_grid=[[0.0]]),
            ValueError,
            "nuisance_grid positive",
        ),
        (lambda: OnOff().statistic("waldo"), ValueError, "statistic must be one of"),
    ],
)
def test_invalid_inputs_raise_naming_the_argument(call, error, match):
    with pytest.raises(error, match=match):
        call()


# Monte Carlo checks of the exact laws: at each case, the frequency of Λ ≤ c over N
# simulations is binomial with the exact probability cdf(c); each of the m assertions
# uses an exact binomial test at significance 1 − 0.999^(1/m) (Šidák), so the whole
# test fails by chance with probability at most 0.001 (test-plan §2).
_LEVELS = (0.68, 0.9, 0.95)
_CASES = [
    (GaussianMean(1), "waldo", [[0.0], [1.5], [-4.0]]),
    (GaussianMean(2, prior_scale=1.0), "log_posterior", [[0.0, 0.0], [1.0, -2.0]]),
    (Heteroscedastic(1), "distance", [[0.0], [-3.0], [4.8]]),
    (Heteroscedastic(2), "distance", [[0.0, 0.0], [3.0, -1.0], [-4.5, 0.2]]),
    (Counting(), "likelihood_ratio", [[0.0], [0.4], [2.5]]),
    (OnOff(), "profile_likelihood_ratio", [[0.0, 0.6], [2.0, 1.4]]),
    (OnOff(), "fixed_background", [[0.0, 1.4], [4.0, 0.8]]),
]


@pytest.mark.slow
def test_exact_laws_agree_with_simulation():
    # the frequency's standard error is at most √(0.25/N) = 0.0011, so a law that misstates
    # the probability by 0.005 is rejected (more than 4.5 standard errors at the Šidák
    # significance of about 2e-5)
    n_simulations = 200_000
    n_assertions = sum(len(thetas) for *_, thetas in _CASES) * len(_LEVELS)
    significance = 1 - 0.999 ** (1 / n_assertions)
    rng = np.random.default_rng(20261205)
    for model, statistic, thetas in _CASES:
        for theta in np.asarray(thetas, dtype=np.float64):
            repeated = np.repeat(theta[None], n_simulations, axis=0)
            # OnOff simulates at (θ, ν) and evaluates at θ, its first column
            values = model.evaluate(
                repeated[:, : model.theta_dim],
                model.simulate(repeated, rng=rng),
                statistic=statistic,
            )
            law = model.law(theta[None], statistic=statistic)
            for level in _LEVELS:
                cutoff = law.ppf(level)
                probability = law.cdf(cutoff)[0]
                hits = int((values <= cutoff[0]).sum())
                pvalue = stats.binomtest(hits, n_simulations, probability).pvalue
                assert pvalue > significance, (model, statistic, theta, level, hits, probability)
