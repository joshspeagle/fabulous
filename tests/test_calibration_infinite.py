"""Infinite and rounded values of the statistic: infinity is its largest value (spec §4), and a
discrete statistic's values are the same however they are batched (spec §7.2)."""

import warnings

import numpy as np
import pytest
import torch
from scipy import stats

import fabulous as fab
from fabulous.calibration._discrete import upper_edges
from fabulous.calibration._quantile import NormalScores, Quantile, Standardized
from fabulous.calibration.backends import NeuralMonotone, boosting_monotone, boosting_quantile
from tests.calibration_cases import QUICK
from tests.exact_coverage import RECORDED, ScaledNoise, law_coverage

METHODS = ["quantile", "quantile_conformal", "pvalue", "marginal_conformal", "partition"]
LEVELS = [0.68, 0.9]


def _calibrator(statistic, method, **options):
    estimator = {"quantile": QUICK, "quantile_conformal": QUICK, "pvalue": NeuralMonotone(epochs=5)}
    return fab.Calibrator(
        statistic,
        method=method,
        levels=LEVELS,
        estimator=estimator.get(method),
        random_state=2,
        **options,
    )


def _distance(theta, x):
    return (x[:, 0] - theta[:, 0]) ** 2


def _rounded_distance(theta, x):
    return np.round(4 * np.abs(x[:, 0] - theta[:, 0]))


@pytest.fixture
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.FabulousWarning)
        yield


@pytest.mark.usefixtures("quiet")
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize(
    ("method", "target"),
    [
        *((method, Standardized) for method in METHODS),
        ("quantile", NormalScores),
        ("quantile_conformal", NormalScores),
    ],
)
def test_sets_pvalues_and_critical_values_agree_on_every_pair(
    method, target, discrete, monkeypatch
):
    monkeypatch.setattr(Quantile, "target", target)
    # θ in [−3, −1] and [1, 3], with 40% of the statistics infinite in the second
    rng = np.random.default_rng(0)
    theta = rng.uniform(1, 3, (2000, 1)) * rng.choice([-1, 1], (2000, 1))
    x = theta + rng.standard_normal((2000, 1))
    x[(theta > 0) & (rng.random((2000, 1)) < 0.4)] = np.inf
    statistic = fab.Statistic(_rounded_distance if discrete else _distance, discrete=discrete)
    calibrator = _calibrator(statistic, method).fit(theta, x)
    # into the gap and outside the calibrated range, with values that no pair has
    grid = np.linspace(-6, 6, 49)[:, None]
    observed = np.array([-30.0, -2.0, 0.3, 2.0, 1e8, np.inf])[:, None]
    sets = calibrator.confidence_sets(grid, observed, LEVELS)
    i, j = np.indices((len(observed), len(grid))).reshape(2, -1)
    expected = sets.mask.transpose(0, 2, 1).reshape(-1, len(LEVELS))
    np.testing.assert_array_equal(calibrator.contains(grid[j], observed[i], LEVELS), expected)
    np.testing.assert_array_equal(sets[i].contains(grid[j]), expected)
    t = statistic.paired(grid[j], observed[i])
    cutoffs = calibrator.critical_values(grid[j], LEVELS)
    # the one exception: outside the calibration parameters and in their gap, infinity is
    # excluded whatever the critical value
    outside = calibrator._fitted.extrapolation.beyond(grid[j], np.empty((1, 0))) > 0
    excluded = np.isposinf(t) & outside
    np.testing.assert_array_equal((t[:, None] <= cutoffs) & ~excluded[:, None], expected)
    if not method.startswith("quantile"):
        pvalues = calibrator.pvalues(grid, observed)
        np.testing.assert_array_equal(pvalues.sets(LEVELS).mask, sets.mask)
    # infinity is in the sets where it has probability above α, and never without pairs near θ
    at_infinity = sets.mask[-1, 1]
    near = (np.abs(grid[:, 0]) >= 1) & (np.abs(grid[:, 0]) <= 3)
    assert at_infinity[near & (grid[:, 0] > 1.5)].all()
    assert not at_infinity[(np.abs(grid[:, 0]) < 0.5) | (np.abs(grid[:, 0]) > 4)].any()
    if method in ("marginal_conformal", "partition"):
        randomized = calibrator.confidence_sets(grid, observed, LEVELS, randomize=True, rng=3)
        np.testing.assert_array_equal(
            randomized[i].contains(grid[j]),
            randomized.mask.transpose(0, 2, 1).reshape(-1, len(LEVELS)),
        )
        assert not (randomized.mask & ~sets.mask).any()


@pytest.mark.usefixtures("quiet")
def test_infinity_is_excluded_only_where_every_nuisance_value_extrapolates():
    rng = np.random.default_rng(0)
    theta = rng.random((2000, 2))
    t = np.where(rng.random(2000) < 0.4, np.inf, rng.random(2000))
    # ν = 5 lies outside the calibration parameters, and ν = 0.5 inside
    for nuisance, far in [([[0.5], [5.0]], False), ([[5.0], [6.0]], True)]:
        calibrator = _calibrator(None, "partition", nuisance_grid=np.array(nuisance))
        calibrator.fit_statistics(theta, t)
        points, level = np.array([[0.5], [9.0]]), np.array([0.9])
        assert np.isposinf(calibrator.critical_values(points, 0.9)).all()
        accepted = calibrator._fitted.accepts(np.full(2, np.inf), points, level)
        np.testing.assert_array_equal(accepted, [[not far, False]])


@pytest.mark.usefixtures("quiet")
@pytest.mark.parametrize("share", [0.0, 0.05, 0.2, 0.3])
@pytest.mark.parametrize("atoms", [False, True])
@pytest.mark.parametrize(
    ("method", "target"),
    [
        ("quantile", Standardized),
        ("quantile", NormalScores),
        ("quantile_conformal", Standardized),
        ("quantile_conformal", NormalScores),
        ("pvalue", None),
    ],
)
def test_infinity_is_accepted_exactly_where_it_has_probability_above_alpha(
    method, target, atoms, share, monkeypatch
):
    # with atoms, the largest finite value alone has probability above α
    monkeypatch.setattr(Quantile, "target", target)
    rng = np.random.default_rng(0)
    theta, t = rng.random((4000, 1)), rng.random(4000)
    if atoms:
        t = rng.choice([0.0, 1.0, 2.0], 4000, p=[0.45, 0.3, 0.25])
    t[rng.random(4000) < share] = np.inf
    # leaves of 500 pairs know a share of 0.2 within 0.018, so that chance does not take it to α
    leaf = {"min_samples_leaf": 500}
    estimator = boosting_monotone(1, **leaf) if method == "pvalue" else boosting_quantile(**leaf)
    calibrator = fab.Calibrator(method=method, levels=0.9, estimator=estimator, random_state=1)
    calibrator.fit_statistics(theta, t)
    grid = np.linspace(0.1, 0.9, 9)[:, None]
    accepted = calibrator._fitted.accepts(np.full(9, np.inf), grid, np.array([0.9]))
    np.testing.assert_array_equal(accepted, np.full((1, 9), share > 0.1))
    if share > 0 or method != "pvalue":
        # a "pvalue" critical value at the largest of finite calibration statistics is infinite
        infinite = np.isinf(calibrator.critical_values(grid))
        np.testing.assert_array_equal(infinite, np.full(9, share > 0.1))


@pytest.mark.usefixtures("quiet")
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_a_parameter_ruled_out_just_past_the_calibration_parameters_is_excluded(method, discrete):
    # as past the bound of a prior, by less than the distance at which θ extrapolates, where
    # every value of the statistic is infinite and no pair says so
    def ruled_out(theta, x):
        return np.where(theta[:, 0] > 1, np.inf, _rounded_distance(theta, x))

    rng = np.random.default_rng(0)
    theta = rng.random((2000, 1))
    x = theta + rng.standard_normal((2000, 1))
    calibrator = _calibrator(fab.Statistic(ruled_out, discrete=discrete), method).fit(theta, x)
    past = np.array([[1.002]])
    assert calibrator._fitted.extrapolation.beyond(past, np.empty((1, 0))) == 0
    assert not calibrator.confidence_sets(past, x[:20], LEVELS).mask.any()


@pytest.mark.usefixtures("quiet")
def test_the_default_quantile_cutoff_is_infinite_also_above_a_long_tail():
    # the largest finite statistic is about 10⁶ times the median, too far for the network to
    # reach, so that the infinite cutoff comes from the quantile of 1{Λ = ∞}
    rng = np.random.default_rng(0)
    theta, t = rng.random((2000, 1)), rng.standard_cauchy(2000) ** 2
    t[rng.random(2000) < 0.3] = np.inf
    calibrator = fab.Calibrator(levels=0.9, random_state=1).fit_statistics(theta, t)
    assert np.isinf(calibrator.critical_values(np.linspace(0, 1, 21))).all()


@pytest.mark.usefixtures("quiet")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("error", [1e-5, -1e-5])
@pytest.mark.parametrize("on_theta", [True, False])
def test_the_membership_of_a_discrete_statistic_does_not_depend_on_the_batches(
    method, error, on_theta
):
    # a network in float32 rounds a pair evaluated alone differently, here by about 50 units of
    # roundoff of the typical value with on_theta, and by 15 without
    def value(theta, x):
        values = np.abs(x[:, 0] - on_theta * theta[:, 0])
        return values + (error if len(theta) == 1 else 0)

    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 9, (3000, 1))
    x = rng.poisson(theta + 1).astype(float)
    calibrator = _calibrator(fab.Statistic(value, discrete=True), method).fit(theta, x)
    held = rng.uniform(0, 9, (300, 1))
    observed = rng.poisson(held + 1).astype(float)
    whole = calibrator.contains(held, observed, LEVELS)
    alone = calibrator.contains(held, observed, LEVELS, batch_size=1)
    np.testing.assert_array_equal(alone, whole)


@pytest.mark.usefixtures("quiet")
@pytest.mark.parametrize("method", METHODS)
def test_a_float32_network_gives_the_same_sets_one_pair_at_a_time(method):
    torch.manual_seed(0)
    layers = [torch.nn.Linear(2, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1)]
    network = torch.nn.Sequential(*layers)

    def value(theta, x):
        with torch.no_grad():
            pairs = torch.tensor(np.column_stack([theta / 9, x / 9]), dtype=torch.float32)
            return network(pairs)[:, 0].abs().numpy()

    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 9, (2000, 1))
    x = rng.poisson(theta).astype(float)
    calibrator = _calibrator(fab.Statistic(value, discrete=True), method).fit(theta, x)
    held = rng.uniform(0, 9, (500, 1))
    observed = rng.poisson(held).astype(float)
    whole = calibrator.contains(held, observed, LEVELS)
    alone = calibrator.contains(held, observed, LEVELS, batch_size=1)
    np.testing.assert_array_equal(alone, whole)


@pytest.mark.usefixtures("quiet")
@pytest.mark.parametrize("large", [1e6, 1e14, 1e30])
@pytest.mark.parametrize("method", ["quantile", "pvalue", "marginal_conformal", "partition"])
def test_a_large_value_of_a_few_statistics_does_not_change_the_sets(method, large):
    # |x − θ| for a Poisson count x, and one large value for 1% of the pairs. The learner of
    # "quantile" rounds its fit on the scale of that value, by an amount that depends on the
    # version of scikit-learn, so its cutoff is compared with that fit
    rng = np.random.default_rng(0)
    theta = rng.uniform(1, 9, (4000, 1))
    x = rng.poisson(theta).astype(float)
    x[rng.random((4000, 1)) < 0.01] = -1
    grid, counts = np.array([[3.0], [5.0]]), np.arange(20.0)[:, None]
    estimator = {"quantile": boosting_quantile(), "pvalue": boosting_monotone(1)}.get(method)

    def mask(value):
        def distance(theta, x):
            return np.where(x[:, 0] < 0, value, np.abs(x[:, 0] - theta[:, 0]))

        statistic = fab.Statistic(distance, discrete=True)
        calibrator = fab.Calibrator(
            statistic, method=method, levels=0.9, estimator=estimator, random_state=0
        ).fit(theta, x)
        sets = calibrator.confidence_sets(grid, counts, 0.9).mask.reshape(20, 2)
        t = np.abs(counts - grid.T)
        np.testing.assert_array_equal(sets, t <= calibrator.critical_values(grid, 0.9))
        if method == "quantile":
            fit = calibrator._method.predict(grid).ravel()
            np.testing.assert_array_equal(sets, t <= np.where(t >= fit, t, np.inf).min(axis=0))
        return sets

    given, infinite = mask(large), mask(np.inf)
    if method == "quantile":
        assert ((stats.poisson.pmf(counts, grid.T) * given).sum(axis=0) >= 0.9).all()
    else:
        np.testing.assert_array_equal(given, infinite)


@pytest.mark.usefixtures("quiet")
@pytest.mark.parametrize("method", ["quantile", "marginal_conformal", "partition"])
def test_values_that_differ_by_1e_7_of_their_size_are_two_values(method):
    # P(Λ > 1) = 0.4, so the critical value of level 0.5 is 1 and excludes the next value
    rng = np.random.default_rng(0)
    theta, values = rng.random((4000, 1)), np.array([1.0, 1 + 1e-7, 2.0])
    x = rng.choice(3, (4000, 1), p=[0.6, 0.3, 0.1])
    statistic = fab.Statistic(lambda theta, x: values[x[:, 0].astype(int)], discrete=True)
    estimator = boosting_quantile() if method == "quantile" else None
    calibrator = fab.Calibrator(
        statistic, method=method, levels=0.5, estimator=estimator, random_state=0
    ).fit(theta, x)
    mask = calibrator.confidence_sets(np.array([[0.3], [0.7]]), np.arange(3)[:, None]).mask
    np.testing.assert_array_equal(mask.reshape(3, 2), [[True] * 2, [False] * 2, [False] * 2])


def test_the_edge_of_a_value_is_its_tolerance_or_half_the_gap_to_the_next():
    # the tolerance is 64 units of roundoff of float32, of the value or of the typical size 1
    # if larger, and does not depend on the largest value
    values = np.array([0.0, 1.0, 1.0 + 1e-15, 1.0 + 1e-6, 2.0, 2.0, 1e30, np.inf])
    tolerance, half = 2.0**-17, 1 + 5e-7
    expected = [
        *(tolerance, half, half, (1 + 1e-6) * (1 + tolerance)),
        *(2 + 2 * tolerance, 2 + 2 * tolerance, 1e30 * (1 + tolerance), np.inf),
    ]
    edges = upper_edges(values, 1.0)
    np.testing.assert_allclose(edges, expected, rtol=1e-14)
    # a cutoff just above a value moves to that value's edge, never below the cutoff
    cutoffs = np.nextafter(values[:-1], np.inf)
    assert (edges[np.searchsorted(edges, cutoffs)] >= cutoffs).all()
    # with no typical size, 0 has no tolerance, and stays distinct from infinity
    np.testing.assert_array_equal(upper_edges(np.array([0.0, np.inf]), 0.0), [0.0, np.inf])
    # as for the smallest value that ties with each statistic, which negates them
    np.testing.assert_array_equal(upper_edges(np.array([-np.inf, 0.0]), 0.0), [-np.inf, 0.0])


@pytest.mark.slow
@pytest.mark.usefixtures("quiet")
@pytest.mark.parametrize("share", [0.05, 0.09, 0.12, 0.2])
@pytest.mark.parametrize("method", ["quantile", "pvalue"])
def test_default_sets_cover_whatever_the_share_of_infinite_statistics(method, share):
    # within the recorded error on a smooth scale, as for the hard cases of
    # test_calibration_coverage. Below α = 0.1, the critical value at 0.9 stays finite, where
    # the coverage is at most 0.9 plus that error for 0.05. The share 0.3 is the hard case
    # "infinite" there
    model = ScaledNoise(np.ones_like, -1, 1, infinite=share)
    grid = np.linspace(-1, 1, 200)[:, None]
    deficits = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        theta = model.prior.sample(10_000, rng=rng)
        calibrator = fab.Calibrator(
            model.statistic(), method=method, levels=[0.68, 0.9, 0.95], random_state=rng
        ).fit(theta, model.simulate(theta, rng=rng))
        cutoffs = calibrator.critical_values(grid, [0.68, 0.9, 0.95])
        covered = law_coverage(model.law(grid), cutoffs)
        deficits.append(([0.68, 0.9, 0.95] - covered).max(axis=0))
        if share == 0.05:
            assert np.isfinite(cutoffs[:, 1]).all()
    mean, sd = (np.array(values) for values in RECORDED["heteroscedastic", method])
    assert (np.mean(deficits, axis=0) <= mean + 3 * sd).all()
