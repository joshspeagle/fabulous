"""Confidence sets described without a grid, by draws from them."""

import math
import pickle
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

import fabulous as fab
from fabulous.calibration import _ellipsoid
from fabulous.calibration.backends import NeuralQuantile, boosting_monotone, boosting_quantile

plt.switch_backend("Agg")

# a sampled set has no warning unless a test says so
pytestmark = pytest.mark.filterwarnings("error::fabulous.FabulousWarning")

RADIUS = 2.0


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _ball(p, radius=1.0):
    return math.exp(0.5 * p * math.log(math.pi) - math.lgamma(0.5 * p + 1)) * radius**p


def _check_volumes(sets, exact, slack=0.0):
    # within 4 of the standard errors that the sets return, and the slack of a reference
    assert (np.abs(sets.volume / exact - 1) < 4 * sets.volume_error + slack).all()


def _fit(statistic, theta, x, **options):
    options = {"levels": 0.9, "random_state": 2} | options
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # the budget warning
        return fab.Calibrator(statistic, **options).fit(theta, x)


def _known(function, p=2, levels=0.9, width=10.0):
    # a calibrator of a statistic with the critical value RADIUS² at every θ and level, so that
    # the sets are {θ : λ(x; θ) ≤ RADIUS²}
    theta = np.random.default_rng(0).uniform(-width, width, (4000, p))
    calibrator = fab.Calibrator(fab.Statistic(function), method="marginal_conformal", levels=levels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        return calibrator.fit_statistics(theta, np.full(len(theta), RADIUS**2))


def _distance(theta, x):
    return ((x - theta) ** 2).sum(axis=1)


def _around(*center, scale=1.0, n=2000):
    rng = np.random.default_rng(7)
    return np.array(center) + scale * rng.standard_normal((n, len(center)))


def _gaussian(p):
    model = fab.examples.GaussianMean(p)
    theta = 3 * np.random.default_rng(0).standard_normal((4000, p))
    x = model.simulate(theta, rng=1)
    return model, _fit(model.posterior, theta, x, method="marginal_conformal")


def _radius(model, calibrator, level):
    # of the sets {−log π(θ ∣ x) ≤ ĉ}, balls around the posterior's mean
    p = model.theta_dim
    variance = model.posterior.cov(np.zeros((1, p))).flat[0]
    cutoff = calibrator.critical_values(np.zeros((1, p)), level)[0]
    return math.sqrt(2 * variance * (cutoff - 0.5 * p * math.log(2 * math.pi * variance)))


@pytest.mark.parametrize("p", [1, 2, 3])
def test_sampled_sets_have_the_exact_volumes_and_intervals_of_a_gaussian_model(p):
    model, calibrator = _gaussian(p)
    x = np.linspace(-1, 2, 4 * p).reshape(4, p)
    sets = calibrator.sample_sets(x, rng=3)
    radius = _radius(model, calibrator, 0.9)
    assert sets.found.all() and (sets.volume_error <= 0.02).all() and (sets.calls < 25_000).all()
    _check_volumes(sets, _ball(p, radius))
    exact = model.posterior.mean(x)[:, None, :, None] + radius * np.array([-1, 1])
    short = (sets.intervals() - exact) * [1, -1] / (2 * radius)
    # the ends are members, short by less than 0.1% of the length up to 5 parameters in the
    # record of the experiment
    assert (short > -1e-12).all() and short.max() < 0.01
    members = sets.points(1, 0.9)
    assert calibrator.contains(members, np.repeat(x[1:2], len(members), axis=0)).all()


def test_the_error_of_a_volume_is_that_of_repeated_draws():
    calibrator = _known(_distance)
    sets = calibrator.sample_sets(np.zeros((200, 2)), start=_around(0, 0), rng=0)
    z = (sets.volume / _ball(2, RADIUS) - 1) / sets.volume_error
    # the root mean square of 200 standard normal values has a standard error of 0.05
    assert abs(math.sqrt(np.mean(z**2)) - 1) < 4 * 0.05


def test_two_pieces_and_a_ring_have_their_volumes_and_intervals():
    start = np.concatenate([_around(5, 0), _around(-5, 0)])
    pieces = _known(lambda theta, x: (np.abs(theta[:, 0]) - 5) ** 2 + theta[:, 1] ** 2)
    sets = pieces.sample_sets([[0.0]], start=start, rng=0)
    _check_volumes(sets, 2 * _ball(2, RADIUS))
    np.testing.assert_allclose(sets.intervals()[0, 0], [[-7, 7], [-2, 2]], atol=0.05)
    assert abs(np.mean(sets.points(0, 0.9)[:, 0] > 0) - 0.5) < 0.05

    ring = _known(lambda theta, x: (np.linalg.norm(theta, axis=1) - 5) ** 2)
    sets = ring.sample_sets([[0.0]], start=_around(0, 0, scale=4), rng=0)
    _check_volumes(sets, _ball(2, 7) - _ball(2, 3))
    np.testing.assert_allclose(sets.intervals()[0, 0], [[-7, 7], [-7, 7]], atol=0.05)


def test_the_units_of_the_parameters_do_not_matter():
    units = np.array([1e12, 1e-4])
    calibrator = _known(lambda theta, x: _distance(theta / units, x), width=10 * units)
    sets = calibrator.sample_sets([[0.0, 0.0]], start=_around(0, 0) * units, rng=0)
    _check_volumes(sets, _ball(2, RADIUS) * units.prod())
    np.testing.assert_allclose(sets.intervals()[0, 0] / units[:, None], [[-2, 2]] * 2, atol=0.05)


def test_a_support_cuts_the_sets_and_the_statistic_is_not_evaluated_outside():
    def rate(theta, x):
        return np.where(theta[:, 0] < 0, np.nan, _distance(theta, x))

    calibrator = _known(rate)
    sets = calibrator.sample_sets([[0.0, 0.0]], support=[[0, np.inf], [-9, 9]], start=_around(0, 0))
    _check_volumes(sets, _ball(2, RADIUS) / 2)
    np.testing.assert_allclose(sets.intervals()[0, 0], [[0, 2], [-2, 2]], atol=0.05)
    assert sets.contains([[0.1, 0.0]]).all() and not sets.contains([[-0.1, 0.0]]).any()
    with pytest.raises(ValueError, match=r"observation 0 failed .* pass them as support="):
        calibrator.sample_sets([[0.0, 0.0]], start=_around(0, 0))


def test_an_error_out_of_reach_ends_at_max_calls_with_one_warning():
    calibrator = _known(_distance)
    with pytest.warns(fab.SamplingWarning) as caught:
        sets = calibrator.sample_sets(
            np.zeros((3, 2)), error=0.001, max_calls=10_000, start=_around(0, 0), rng=0
        )
    assert [str(each.message)[:31] for each in caught] == ["the volumes of 3 of 3 sets have"]
    assert (sets.calls == 10_000).all() and (sets.volume_error > 0.001).all()
    _check_volumes(sets, _ball(2, RADIUS))


def test_sets_far_from_the_start_are_not_found_and_one_warning_counts_them():
    calibrator = _known(_distance)
    start = np.stack([_around(0, 0), _around(900, 0), _around(0, 900)])
    with pytest.warns(fab.SamplingWarning, match="2 of 3 sets were not found") as caught:
        sets = calibrator.sample_sets(np.zeros((3, 2)), start=start, rng=0)
    assert len(caught) == 1
    np.testing.assert_array_equal(sets.found, [[True], [False], [False]])
    for values in (sets.volume, sets.volume_error, sets.intervals()[:, 0, 0]):
        assert np.isfinite(values[0]).all() and np.isnan(values[1:]).all()
    assert sets.points(1, 0.9).shape == (0, 2) and (sets.calls[1:] > 20_000).all()
    assert "not found" in sets._repr_html_()


def test_a_set_cut_by_the_first_ellipsoid_is_drawn_again_in_a_larger_one():
    member = _ellipsoid._Member(lambda theta: (theta**2).sum(axis=1) <= 1)
    for radius, cut in ((0.95, False), (0.8, True)):  # enlarged once to 1.045 and to 0.88
        shape = _ellipsoid._Ellipsoid(np.zeros(2), np.eye(2), radius)
        rng = np.random.default_rng(0)
        _, members, volume, error, edge = _ellipsoid._draws(member, shape, 0.02, 100_000, rng)
        assert edge == cut and len(members) <= 5000
        exact = _ball(2, 1.1 * radius if cut else 1)
        assert abs(volume / exact - 1) <= 4 * error


def test_a_set_that_the_enlarged_ellipsoid_still_cuts_gives_one_warning():
    # a thin tail to the right, which a start at the left end does not show
    def tail(theta, x):
        wide = np.where(theta[:, 0] > 2, 0.03, 1.0)
        return np.where((np.abs(theta[:, 0] - 49) <= 51) & (np.abs(theta[:, 1]) < wide), 0, 99)

    with pytest.warns(fab.SamplingWarning, match="1 of 1 sets reach the edge") as caught:
        _known(tail, width=200.0).sample_sets([[0.0]], start=_around(0, 0, scale=0.3), rng=1)
    assert len(caught) == 1


def _bend(theta, by):
    # moves the second parameter by a multiple of the square of the first, which keeps volumes
    return theta + by * theta[:, :1] ** 2 * np.eye(theta.shape[1])[1]


def test_a_cut_that_the_search_for_the_ends_finds_is_warned_about_and_wide_draws_mend_it():
    # a strongly curved set, and a start too narrow to show its tips. With this seed no draw in
    # the ellipsoid comes near its edge
    calibrator = _known(lambda theta, x: (_bend(theta, -6) ** 2).sum(axis=1), p=5)
    start = _bend(_around(0, 0, 0, 0, 0, scale=0.33), 6)
    with pytest.warns(fab.SamplingWarning) as caught:
        sets = calibrator.sample_sets([[0.0]], start=start, rng=1)
    told = [str(each.message) for each in caught]
    assert len(told) == 2 and "volumes of 1 of 1 sets have" in told[0]
    assert "1 of 1 sets reach the edge" in told[1]
    # what the warning says to pass
    low, high = sets.intervals()[0, 0].T
    margin = (high - low) / 10
    box = fab.Grid(np.random.default_rng(1).uniform(low - margin, high + margin, (500_000, 5)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        accepted = calibrator.confidence_sets(box, [[0.0]]).points(0, 0.9)
    again = calibrator.sample_sets([[0.0]], start=accepted, error=0.1, rng=2)
    _check_volumes(again, _ball(5, RADIUS))


def test_repeated_rows_of_a_start_count_once():
    # resampled draws, of which the sets hold one or a few, each many times: too few for a shape
    calibrator = _known(_distance, p=5)
    rng = np.random.default_rng(0)
    few = 2.2 * rng.standard_normal((20, 50, 5))
    start = np.stack([each[rng.integers(50, size=2000)] for each in few])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.SamplingWarning)
        volumes = calibrator.sample_sets(np.zeros((20, 5)), start=start, rng=0).volume
    assert (np.isnan(volumes) | (volumes > 0.5 * _ball(5, RADIUS))).all()


def test_a_set_is_found_only_with_2p_plus_1_members_among_the_draws():
    angle = np.linspace(0, 2 * np.pi, 500)
    ring = np.column_stack([np.cos(angle), np.sin(angle)])
    counts = []
    for seed in range(40):
        found = _ellipsoid.describe(
            lambda theta: np.abs(np.linalg.norm(theta, axis=1) - 1) < 3e-4,
            ring,
            0.02,
            10_000,
            np.random.default_rng(seed),
        )
        counts.append(len(found.members))
        assert np.isnan(found.volume) == (counts[-1] == 0)
    assert min(counts) == 0 and min(filter(None, counts)) >= 5


def test_starts_are_draws_for_all_observations_or_for_each_or_a_posterior():
    model, calibrator = _gaussian(2)
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    draws = _around(0.5, 0.5, scale=1.5, n=5000)
    shared = calibrator.sample_sets(x, start=draws, rng=0)
    each = calibrator.sample_sets(x, start=np.stack([draws, draws]), rng=0)
    np.testing.assert_array_equal(shared.volume, each.volume)
    given = calibrator.sample_sets(x, start=model.posterior, rng=0)
    np.testing.assert_array_equal(given.volume, calibrator.sample_sets(x, rng=0).volume)
    assert (np.abs(given.volume / shared.volume - 1) < 0.08).all()


def test_each_level_has_its_own_set():
    model, calibrator = _gaussian(2)
    sets = calibrator.sample_sets([[0.0, 1.0]], [0.9, 0.5], rng=0)
    _check_volumes(sets, [_ball(2, _radius(model, calibrator, level)) for level in (0.9, 0.5)])
    half = sets.at(0.5)
    assert half.levels.tolist() == [0.5] and half.volume.tolist() == [[sets.volume[0, 1]]]
    np.testing.assert_array_equal(half.points(0, 0.5), sets.points(0, 0.5))
    with pytest.raises(ValueError, match=r"level 0\.7 is not among these sets' levels, 0\.9, 0\.5"):
        sets.points(0, 0.7)


OPTIONS = {
    "quantile": {"estimator": NeuralQuantile(epochs=5)},
    "pvalue": {"estimator": boosting_monotone(1)},
    "marginal_conformal": {},
    "partition": {},
}


@pytest.mark.parametrize("method", OPTIONS)
def test_sampled_sets_agree_with_those_on_a_grid(method):
    model = fab.examples.Heteroscedastic(1)
    theta = model.prior.sample(4000, rng=0)
    calibrator = _fit(
        model.statistic(), theta, model.simulate(theta, rng=1), method=method, **OPTIONS[method]
    )
    grid, x = fab.Grid.regular([-4, 4], 8001), np.array([[0.5], [1.5]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # the budget of "pvalue"
        on_grid = calibrator.confidence_sets(grid, x)
        sets = calibrator.sample_sets(x, start=[[-1.0], [0.5], [3.0]], rng=0)
    _check_volumes(sets, on_grid.volume, slack=0.002)
    np.testing.assert_allclose(sets.intervals(), on_grid.intervals(), atol=0.01)


@pytest.mark.parametrize("method", ["quantile", "pvalue"])
def test_a_discrete_statistic_is_decided_as_on_a_grid(method):
    model = fab.examples.Counting()
    theta = model.prior.sample(4000, rng=0)
    options = OPTIONS[method]
    calibrator = _fit(
        model.statistic(), theta, model.simulate(theta, rng=1), method=method, **options
    )
    grid, x = fab.Grid.regular([0, 5], 5001, support=[0, np.inf]), np.array([[3.0], [8.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        on_grid = calibrator.confidence_sets(grid, x)
        sets = calibrator.sample_sets(x, support=[0, np.inf], start=theta, rng=0)
    np.testing.assert_allclose(sets.intervals(), on_grid.intervals(), atol=0.01)
    _check_volumes(sets, on_grid.volume, slack=0.002)


@pytest.mark.parametrize("nuisance", ["max", "average"])
def test_sets_of_parameters_of_interest_follow_the_nuisance_strategy(nuisance):
    rng = np.random.default_rng(0)
    parameters = np.column_stack([rng.uniform(-9, 9, (4000, 2)), rng.uniform(0.5, 1.5, 4000)])
    x = parameters[:, :2] + parameters[:, 2:] * rng.standard_normal((4000, 2))
    grid = {"nuisance_grid": np.array([0.5, 1.0, 1.5])} if nuisance == "max" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(
            fab.Statistic(_distance), method="partition", levels=0.9, nuisance=nuisance, **grid
        ).fit(parameters, x, theta_dim=2)
    sets = calibrator.sample_sets([[0.0, 0.0]], start=_around(0, 0, scale=2), rng=0)
    members = sets.points(0, 0.9)
    assert calibrator.contains(members, np.zeros_like(members)).all()
    box = fab.Grid.regular(sets.intervals()[0, 0] + [-0.5, 0.5], 201)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)
        on_grid = calibrator.confidence_sets(box, [[0.0, 0.0]])
    _check_volumes(sets, on_grid.volume, slack=0.01)


def test_names_of_the_calibration_are_those_of_the_sets():
    pandas = pytest.importorskip("pandas")
    model = fab.examples.GaussianMean(2)
    theta = 3 * np.random.default_rng(0).standard_normal((4000, 2))
    frame = pandas.DataFrame(theta, columns=["mass", "age"])
    calibrator = _fit(
        model.posterior, frame, model.simulate(theta, rng=1), method="marginal_conformal"
    )
    sets = calibrator.sample_sets(np.zeros((2, 2)), [0.5, 0.9], rng=0)
    assert sets.names == ("mass", "age")
    assert repr(sets) == "SampledSets(n=2, levels=[0.5, 0.9], dim=2, names=['mass', 'age'])"
    table = sets.to_frame()
    assert list(table.columns) == ["observation", "level", "mass", "age"]
    groups = table.groupby(["observation", "level"])
    assert len(groups) == 4
    for (i, level), rows in groups:
        np.testing.assert_array_equal(rows[["mass", "age"]], sets.points(i, level))
    table.loc[0, "mass"] = np.inf
    assert np.isfinite(sets.points(0, 0.5)).all()
    header = "<th>volume</th><th>relative error</th><th>mass</th><th>age</th>"
    assert header in sets._repr_html_()
    with pytest.raises(ValueError, match=r"start has the names \['age', 'mass'\]"):
        calibrator.sample_sets(np.zeros((1, 2)), start=frame[["age", "mass"]])


def test_a_seed_repeats_the_sets_and_the_other_observations_change_nothing():
    _, calibrator = _gaussian(2)
    x = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    first, again = (calibrator.sample_sets(x, [0.5, 0.9], rng=4) for _ in range(2))
    other = calibrator.sample_sets([[5.0, 5.0], [1.0, 1.0]], [0.5, 0.9], rng=4)
    for level in (0.5, 0.9):
        np.testing.assert_array_equal(first.points(1, level), again.points(1, level))
        np.testing.assert_array_equal(first.points(1, level), other.points(1, level))
    np.testing.assert_array_equal(first.intervals()[1], other.intervals()[1])
    assert not np.array_equal(first.volume, calibrator.sample_sets(x, [0.5, 0.9], rng=5).volume)


def test_a_statistic_with_random_draws_has_one_fixed_set_for_each_observation():
    model = fab.examples.GaussianMean(2)
    theta = 3 * np.random.default_rng(0).standard_normal((4000, 2))
    statistic = fab.Waldo(model.posterior, n_samples=20)  # few, so that the sets differ widely
    calibrator = _fit(statistic, theta, model.simulate(theta, rng=1), method="marginal_conformal")
    sets = calibrator.sample_sets(np.zeros((40, 2)), rng=0)
    members = np.stack([sets.points(i, 0.9)[0] for i in range(40)])
    extremes = np.stack(
        [sets.points(i, 0.9)[np.argmax(sets.points(i, 0.9)[:, 0])] for i in range(40)]
    )
    assert sets.contains(members).all() and sets.contains(extremes).all()
    assert sets[5:9].contains(extremes[5:9]).all()
    # other draws give other sets, which leave out some of the farthest members
    assert 0 < sets.contains(extremes, rng=1).sum() < 40
    # each set is an ellipse, which draws that changed with θ would not give
    x, y = sets.points(0, 0.9).T
    z = np.column_stack([x, y]) - [x.mean(), y.mean()]
    depth = np.einsum("ij,jk,ik->i", z, np.linalg.inv(np.cov(z.T)), z)
    assert depth.max() < 4.5  # 4 for the exact moments of a uniform ellipse


@pytest.mark.parametrize("kind", [fab.ACORE, fab.BFF])
def test_sets_of_statistics_from_a_ratio_need_a_start(kind):
    model = fab.examples.GaussianMean(2)
    theta = 3 * np.random.default_rng(0).standard_normal((4000, 2))

    class Ratio:
        def log_ratio(self, theta, x):
            return -0.5 * np.sum((np.asarray(x) - theta) ** 2, axis=1)

    statistic = kind(Ratio(), reference=theta[:300])
    calibrator = _fit(statistic, theta, model.simulate(theta, rng=1), method="marginal_conformal")
    x = np.array([[0.5, 0.0]])
    with pytest.raises(TypeError, match=rf"{kind.__name__} holds no posterior .* needs start"):
        calibrator.sample_sets(x)
    sets = calibrator.sample_sets(x, start=_around(0, 0), rng=0)
    # a ball around x, whose radius follows from the statistic at one point
    offset = statistic.paired(x, x)[0]
    radius = math.sqrt(2 * (calibrator.critical_values(x)[0] - offset))
    _check_volumes(sets, _ball(2, radius))
    members = sets.points(0, 0.9)
    assert calibrator.contains(members, np.repeat(x, len(members), axis=0)).all()


def test_members_outside_the_calibration_give_one_warning_and_other_tests_none():
    inside = _known(_distance, width=2.2)  # wider than the sets, narrower than the search
    sets = inside.sample_sets(np.zeros((2, 2)), start=_around(0, 0), rng=0)  # without a warning
    assert sets.found.all()
    with pytest.warns(fab.CalibrationWarning, match="parameter values lie in a gap") as caught:
        inside.sample_sets(np.full((2, 2), 3.0), start=_around(3, 3), rng=0)
    assert len(caught) == 1


def test_an_infinite_statistic_leaves_out_the_theta_beyond_the_calibration():
    # every statistic above θ = 2 is infinite, so that these θ are in every set as far as the
    # calibration θ reach, and no other θ is
    theta = np.random.default_rng(0).uniform(0, 5, (4000, 1))
    statistic = fab.Statistic(lambda theta, x: np.where(theta[:, 0] > 2, np.inf, 9.0))
    calibrator = fab.Calibrator(
        statistic, levels=0.9, estimator=boosting_quantile(), random_state=2
    ).fit_statistics(theta, np.where(theta[:, 0] > 2, np.inf, theta[:, 0]))
    with pytest.warns(fab.CalibrationWarning, match="critical value is infinite") as caught:
        sets = calibrator.sample_sets([[0.0]], start=[[-3.0], [4.0], [8.0]], rng=0)
    assert len(caught) == 1
    np.testing.assert_allclose(sets.intervals()[0, 0, 0], [2, 5], atol=0.1)


def test_the_budget_of_a_pvalue_calibrator_is_warned_about_once():
    model = fab.examples.Heteroscedastic(1)
    theta = model.prior.sample(1000, rng=0)
    options = {"method": "pvalue", "estimator": boosting_monotone(1)}
    calibrator = _fit(model.statistic(), theta, model.simulate(theta, rng=1), **options)
    with pytest.warns(fab.CalibrationWarning) as caught:
        calibrator.sample_sets([[0.0], [0.5]], start=[[-2.0], [0.5], [2.0]], rng=0)
    assert ["pairs are few for level 0.9" in str(each.message) for each in caught] == [True]


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"error": 0}, ValueError, r"error must be a relative error in \(0, 1\)"),
        ({"max_calls": 100}, ValueError, "max_calls must be at least 10000"),
        ({"support": [0, 1]}, ValueError, r"support must have shape \(2, 2\)"),
        ({"support": [[0, 1], [1, 0]]}, ValueError, "a lower and a larger upper bound"),
        ({"start": np.zeros((9, 3))}, ValueError, r"start must have shape \(n, 2\)"),
        ({"start": np.ones((3, 9, 2))}, ValueError, r"or \(1, s, 2\) with the draws of each"),
        ({"start": np.ones((9, 2))}, ValueError, "at least 5 distinct draws of θ, got 1"),
        ({"start": np.eye(9)[:, :2] * [1, 0]}, ValueError, "at least 5 distinct draws"),
        ({"start": [[i, 1] for i in range(9)]}, ValueError, "every parameter, and column 1"),
        ({"start": np.full((1, 9, 2), np.nan)}, ValueError, r"start\[0\] must be finite"),
        ({"start": stats.norm()}, TypeError, "start must be a posterior with log_prob"),
        ({"start": fab.examples.GaussianMean(2).prior}, TypeError, r"start=prior\.sample\(2000"),
        ({"level": 0.95, "start": None}, TypeError, "Statistic holds no posterior"),
    ],
)
def test_wrong_options_raise_with_what_to_pass(options, error, message):
    calibrator = _known(_distance)
    with pytest.raises(error, match=message):
        calibrator.sample_sets(np.zeros((1, 2)), **({"start": _around(0, 0)} | options))


def test_a_posterior_whose_draws_have_another_shape_is_refused():
    class Posterior:
        def log_prob(self, theta, x):
            return -((np.asarray(theta) - x) ** 2).sum(axis=1)

        def sample(self, n, x, *, rng):
            return rng.standard_normal((n, len(x), 2))

    with pytest.raises(ValueError, match=r"must return shape \(1, 2000, 2\) .* got \(2000, 1, 2\)"):
        _known(_distance).sample_sets(np.zeros((1, 2)), start=Posterior())


def test_sampled_sets_are_read_only_and_survive_pickle_with_their_membership():
    _, calibrator = _gaussian(2)
    sets = calibrator.sample_sets(np.zeros((2, 2)), support=[[0, 9], [-9, 9]], rng=0)
    sets.points(0, 0.9)[:] = np.nan  # a copy
    sets.intervals()[:] = np.nan
    loaded = pickle.loads(pickle.dumps(sets))
    for each in (sets, loaded):
        assert np.isfinite(each.points(0, 0.9)).all() and np.isfinite(each.intervals()).all()
        for array in (each.volume, each.volume_error, each.found, each.calls, each.levels):
            with pytest.raises(ValueError, match="read-only"):
                array[0] = 0
        np.testing.assert_array_equal(each.contains([[0.1, 0], [-0.1, 0]]), [[True], [False]])


def test_indexing_selects_observations():
    _, calibrator = _gaussian(2)
    sets = calibrator.sample_sets([[0.0, 0.0], [4.0, 4.0], [1.0, 1.0]], [0.5, 0.9], rng=0)
    chosen = sets[[2, 0]]
    assert len(chosen) == 2 and len(sets[1]) == 1 and len(sets[:0]) == 0
    for name in ("volume", "volume_error", "found", "calls"):
        np.testing.assert_array_equal(getattr(chosen, name), getattr(sets, name)[[2, 0]])
    np.testing.assert_array_equal(chosen.intervals(), sets.intervals()[[2, 0]])
    np.testing.assert_array_equal(chosen.points(1, 0.9), sets.points(0, 0.9))
    np.testing.assert_array_equal(chosen.contains([[1, 1], [4, 4]]), [[True, True], [False, False]])


def test_diagnostics_take_sampled_sets_as_their_indicators_and_volumes():
    model, calibrator = _gaussian(2)
    theta = model.prior.sample(60, rng=5)
    sets = calibrator.sample_sets(model.simulate(theta, rng=6), [0.5, 0.9], rng=0)
    inside, options = sets.contains(theta), {"level": 0.9, "n_boot": 0, "rng": 1}
    for given, same in (
        (fab.coverage(sets, theta, **options), fab.coverage(inside[:, 1], theta, **options)),
        (fab.power(sets, theta, **options), fab.power(sets.volume[:, 1], theta, **options)),
        (
            fab.expected_coverage(sets, theta),
            fab.expected_coverage(inside, theta, levels=[0.5, 0.9]),
        ),
    ):
        np.testing.assert_array_equal(given.estimate, same.estimate)
    with pytest.raises(ValueError, match="theta must have shape"):
        fab.power(sets, theta[:, :1], level=0.9)
    with pytest.raises(TypeError, match="ConfidenceSets, which have a grid"):
        fab.plot.compare({"sampled": sets})


def test_exact_diagnostics_take_sampled_sets():
    model, calibrator = _gaussian(2)
    options = {"n_rep": 20, "rng": 1}

    def method(x):
        return calibrator.sample_sets(x, rng=0)

    power = fab.power_exact(method, model.simulate, [[0.0, 0.0]], **options)
    # the volumes are equal but for their errors, at most 0.02 each
    exact = _ball(2, _radius(model, calibrator, 0.9))
    assert abs(power.estimate[0] / exact - 1) < 4 * 0.02 / math.sqrt(20)
    covered = fab.coverage_exact(method, model.simulate, [[0.0, 0.0]], **options)
    same = fab.coverage_exact(calibrator, model.simulate, [[0.0, 0.0]], **options)
    assert covered.estimate == same.estimate


def test_the_power_of_sets_that_were_not_found_raises():
    calibrator = _known(_distance)
    start = np.stack([_around(0, 0), _around(900, 0)])
    with pytest.warns(fab.SamplingWarning, match="not found"):
        sets = calibrator.sample_sets(np.zeros((2, 2)), start=start, rng=0)
    with pytest.raises(ValueError, match="1 of 2 sampled sets were not found"):
        fab.power(sets, np.zeros((2, 2)))


def test_sampled_sets_are_not_made_by_their_class():
    with pytest.raises(TypeError, match=r"made by Calibrator\.sample_sets"):
        fab.SampledSets()


@pytest.mark.parametrize("p", [1, 2, 3])
def test_a_plot_shows_the_members_of_each_level_in_the_layout_of_sets(p):
    _, calibrator = _gaussian(p)
    sets = calibrator.sample_sets(np.zeros((1, p)), [0.5, 0.9], rng=0)
    axes = sets.plot(points=np.zeros((1, p)))
    row = axes if p == 1 else axes[0, 0] if p == 3 else sets.plot(subset=[1])
    assert [text.get_text() for text in row.get_yticklabels()] == ["0.5", "0.9"]
    column = 1 if p == 2 else 0
    for level, bars in zip((0.5, 0.9), row.collections, strict=True):
        drawn = [segment[0, 0] for segment in bars.get_segments()]
        np.testing.assert_array_equal(drawn, sets.points(0, level)[:3000, column])
    if p > 1:
        panel = axes if p == 2 else axes[1, 0]
        offsets = panel.collections[0].get_offsets()
        members = [sets.points(0, level)[:3000, :2] for level in (0.9, 0.5)]
        # the wider set first, so that the narrower shows over it
        np.testing.assert_array_equal(offsets, np.concatenate(members))


def test_a_plot_marks_the_sets_that_were_not_found():
    calibrator = _known(_distance, p=1)
    with pytest.warns(fab.SamplingWarning, match="not found"):
        sets = calibrator.sample_sets([[0.0]], start=_around(5000), rng=0)
    assert [text.get_text() for text in sets.plot().texts] == ["not found"]
    with matplotlib.rc_context(fab.plot.style("dark")):
        calibrator = _known(_distance)
        with pytest.warns(fab.SamplingWarning, match="not found"):
            sets = calibrator.sample_sets([[0.0, 0.0]], start=_around(5000, 0), rng=0)
        assert [text.get_text() for text in sets.plot().texts] == ["not found"]


@pytest.mark.slow
def test_sampled_sets_of_five_parameters_agree_with_a_plain_sample_of_a_learned_set():
    model, x_rng = fab.examples.GaussianMean(5), np.random.default_rng(50)
    statistic = fab.Waldo.from_moments(model.posterior.mean, model.posterior.cov)
    z, outside, tested = [], 0, 0
    for fit in range(3):
        rng = np.random.default_rng([106, fit])
        theta = 3 * rng.standard_normal((50_000, 5))
        calibrator = _fit(statistic, theta, model.simulate(theta, rng=rng), random_state=fit)
        x = model.simulate(model.prior.sample(8, rng=x_rng), rng=x_rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fab.CalibrationWarning)  # members beyond the θ
            sets = calibrator.sample_sets(x, start=model.posterior, rng=rng)
            assert (sets.volume_error <= 0.02).all() and (sets.calls <= 40_000).all()
            for i in range(8):
                # the reference: uniform draws in a box wider than the intervals by a tenth of
                # their lengths on each side
                box = sets.intervals()[i, 0]
                length = np.ptp(box, axis=1)
                low, width = box[:, 0] - 0.1 * length, 1.2 * length
                draws = low + width * rng.random((200_000, 5))
                inside = calibrator.contains(draws, np.repeat(x[[i]], len(draws), axis=0))
                share = inside.mean()
                error = math.hypot(math.sqrt((1 - share) / inside.sum()), sets.volume_error[i, 0])
                z.append((sets.volume[i, 0] / (share * width.prod()) - 1) / error)
                beyond = (draws[inside] < box[:, 0]) | (draws[inside] > box[:, 1])
                outside, tested = outside + beyond.any(axis=1).sum(), tested + inside.sum()
    # 24 standard normal values: the largest, and the root mean square with its standard error
    assert np.abs(z).max() < 4 and math.sqrt(np.mean(np.square(z))) < 1 + 4 / math.sqrt(48)
    # a share of 0.001 is what one end short by about 5% of the length leaves out of a ball
    assert outside / tested < 0.001
