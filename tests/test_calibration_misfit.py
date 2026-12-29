"""The warning of `fit` where the calibration pairs contradict the learned cutoffs (spec §7.8)."""

import re
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

import fabulous as fab
from fabulous.calibration import _misfit
from fabulous.calibration._misfit import Misfit, check_pairs
from fabulous.calibration.backends import NeuralMonotone, boosting_monotone, boosting_quantile
from tests.calibration_cases import QUICK

CONSTANT = DummyRegressor(strategy="quantile", quantile=0.5)


def _pairs(value=5.0):
    # t is uniform on [0, 1], apart from θ in [0.5, 0.53], where it is far above
    rng = np.random.default_rng(0)
    theta, t = rng.random((4000, 1)), rng.random(4000)
    t[(theta[:, 0] > 0.5) & (theta[:, 0] < 0.53)] = value
    return theta, t


def _caught(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in caught if "too low at some θ" in str(w.message)]


@pytest.mark.parametrize(
    ("method", "value", "remedy"),
    [
        ("quantile", 5.0, "simulate more .*, such as boosting_quantile()"),
        ("quantile_conformal", 5.0, "simulate more .*, such as boosting_quantile()"),
        # no learner has a finite cutoff that accepts an infinite statistic
        ("quantile", np.inf, "100% have an infinite statistic, .* removes the excess"),
        ("pvalue", np.inf, "100% have an infinite statistic, .* removes the excess"),
    ],
)
def test_a_fit_warns_once_with_the_range_where_its_cutoffs_are_too_low(method, value, remedy):
    theta, t = _pairs(value=value)
    levels = None if method == "pvalue" else [0.68, 0.9]
    estimator = None if method == "pvalue" else CONSTANT
    calibrator = fab.Calibrator(method=method, levels=levels, estimator=estimator, random_state=1)
    _, messages = _caught(lambda: calibrator.fit_statistics(theta, t))
    assert len(messages) == 1
    # 120 of the pairs are in the range on average, so the worst 100 all are
    pattern = r"100 .* pairs with θ in \[0\.5\d*, 0\.5\d*\], 100% .* "
    assert re.search(pattern + remedy.replace("()", r"\(\)$"), messages[0])
    misfit = calibrator._misfit
    marked = misfit.theta[misfit.excess.any(axis=(0, 2)), 0]
    # a neighborhood of 100 pairs reaches 0.025 to either side
    assert 0.45 < marked.min() < 0.5 < 0.53 < marked.max() < 0.58
    # the ranges of all the neighborhoods with an excess, each around its θ
    low, high = misfit.ranges[:, 0].T
    assert len(low) == misfit.excess.any(axis=2).sum()
    assert (low <= marked).all() and (marked <= high).all()
    assert misfit.bounds[0].tolist() in misfit.ranges[:, 0].tolist()


@pytest.mark.parametrize(
    ("method", "given", "named"),
    [
        ("quantile", None, ", such as boosting_quantile()"),
        ("quantile", boosting_quantile(), "sharper changes in θ"),
        ("pvalue", None, ", such as boosting_monotone(2)"),
        ("pvalue", boosting_monotone(2), "sharper changes in θ"),
    ],
)
def test_the_warning_names_the_columns_the_nominal_share_and_a_learner_not_yet_given(
    method, given, named
):
    rng = np.random.default_rng(0)
    # far from zero, so that four digits would not tell the ends of a range apart
    theta = 59_000 + rng.random((4000, 2))
    beyond = np.zeros((4000, 2), dtype=bool)
    beyond[np.hypot(*(theta - 59_000.25).T) < 0.1, 1] = True
    misfit = Misfit.from_pairs(theta, beyond, np.array([0.68, 0.95]), rng)
    fitted = SimpleNamespace(
        method=fab.Calibrator(method=method, levels=0.9)._resolve().method,
        inputs=SimpleNamespace(names=("mass", "radius"), dim=2),
    )
    _, messages = _caught(lambda: misfit.warn(fitted, np.zeros(4000), given))
    assert "level 0.95, where 5% should" in messages[0]
    assert messages[0].endswith(named)
    ranges = re.findall(r"(\w+) in \[(.*?), (.*?)\]", messages[0])
    assert [name for name, *_ in ranges] == ["mass", "radius"]
    for _, low, high in ranges:
        assert 59_000.1 < float(low) < float(high) < 59_000.4


@pytest.mark.parametrize(("dim", "levels"), [(1, [0.9]), (2, [0.68, 0.9, 0.95])])
def test_exact_cutoffs_warn_in_at_most_5_percent_of_fits(dim, levels):
    # under exact cutoffs of a continuous statistic, t is beyond its cutoff at 1 − α when a
    # uniform variable exceeds 1 − α, for all levels at once. The number of warnings is at
    # most Binomial(200, 0.05), whose mean plus three standard deviations is 19
    levels, warned = np.array(levels), 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        beyond = rng.random((1000, 1)) > levels
        warned += Misfit.from_pairs(rng.random((1000, dim)), beyond, levels, rng).excess.any()
    assert warned <= 19


@pytest.mark.parametrize("method", ["quantile", "quantile_conformal", "pvalue"])
@pytest.mark.parametrize("discrete", [True, False])
def test_a_pair_counts_exactly_when_its_set_misses_its_theta(method, discrete, monkeypatch):
    model = fab.examples.Counting() if discrete else fab.examples.Heteroscedastic(1)
    theta = model.prior.sample(600, rng=0)
    x = model.simulate(theta, rng=1)
    levels = np.array([0.68, 0.9])
    estimator = NeuralMonotone(epochs=2) if method == "pvalue" else QUICK
    calibrator = fab.Calibrator(
        model.statistic(), method=method, levels=levels, estimator=estimator, random_state=2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.FabulousWarning)
        calibrator.fit(theta, x)
        inside = calibrator.contains(theta, x, levels)
    t, rng = model.statistic().paired(theta, x), np.random.default_rng(0)

    def count():
        # the pairs that count when all of them get the second test
        with monkeypatch.context() as patch:
            patch.setattr(Misfit, "from_pairs", lambda *pairs: pairs)
            _, beyond, _, _, missed = check_pairs(calibrator._fitted, theta, t, levels, rng)
        assert (missed is not None) == discrete
        return beyond & missed(np.arange(600)) if discrete else beyond

    beyond = count()
    np.testing.assert_array_equal(beyond, ~inside)
    assert 0 < beyond.sum() < beyond.size
    if discrete:
        # against fewer of the statistic's values, no other pair counts
        monkeypatch.setattr(_misfit, "_ATOMS", 5)
        assert (count() <= beyond).all()


def test_the_second_test_of_the_pairs_near_an_excess_decides_as_one_of_all_the_pairs():
    rng = np.random.default_rng(0)
    theta = rng.random((4000, 1))
    # an excess in [0.2, 0.3] that the second test removes, and one in [0.6, 0.65] that stays
    first = rng.random((4000, 1)) < 0.1
    first |= ((theta > 0.2) & (theta < 0.3)) | ((theta > 0.6) & (theta < 0.65))
    second = first & ~((theta > 0.2) & (theta < 0.3))
    asked = []

    def missed(rows):
        asked.extend(rows)
        return second[rows]

    level = np.array([0.9])
    twice = Misfit.from_pairs(theta, first, level, np.random.default_rng(1), missed)
    once = Misfit.from_pairs(theta, second, level, np.random.default_rng(1))
    assert once.excess.any()
    np.testing.assert_array_equal(twice.excess, once.excess)
    assert twice.worst == once.worst
    assert first[asked].all()
    assert len(asked) < 0.8 * first.sum()


def test_no_warning_where_the_maximum_over_a_nuisance_covers():
    # t = (s(ν) Z)², s = 10^(3ν − 3): the network's cutoffs are too low at small ν, where the
    # sets, which take the largest cutoff over ν, still cover
    rng = np.random.default_rng(0)
    theta = rng.random((10_000, 2))
    t = (10 ** (3 * theta[:, 1] - 3) * rng.standard_normal(10_000)) ** 2
    calibrator = fab.Calibrator(
        levels=0.9, nuisance_grid=np.linspace(0, 1, 11)[:, None], random_state=rng
    )
    _, messages = _caught(lambda: calibrator.fit_statistics(theta, t))
    assert not messages
    # judged at each pair's own ν, as with a grid of no nuisance, the fit has an excess
    own = replace(calibrator._fitted, nuisance_points=np.empty((1, 0)))
    assert check_pairs(own, theta, t, np.array([0.9]), rng).excess.any()
    assert (t <= calibrator.critical_values(theta[:, :1])).mean() > 0.98


def test_the_check_repeats_and_leaves_the_callers_generator_as_it_was():
    theta, t = _pairs()
    calibrator = fab.Calibrator(levels=0.9, estimator=CONSTANT)
    calibrator, _ = _caught(lambda: calibrator.fit_statistics(theta, t))
    rng = np.random.default_rng(3)
    level = np.array([0.9])
    before = rng.bit_generator.state, rng.bit_generator.seed_seq.n_children_spawned
    first, second = (check_pairs(calibrator._fitted, theta, t, level, rng) for _ in range(2))
    assert (rng.bit_generator.state, rng.bit_generator.seed_seq.n_children_spawned) == before
    np.testing.assert_array_equal(first.excess, second.excess)
    np.testing.assert_array_equal(first.theta, second.theta)


@pytest.mark.parametrize("method", ["marginal_conformal", "partition"])
def test_split_conformal_fits_are_not_checked(method):
    _, messages = _caught(lambda: fab.Calibrator(method=method).fit_statistics(*_pairs()))
    assert not messages


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(3))
def test_the_regressor_tutorial_warns_at_the_lower_end_of_its_proposal(seed):
    # the coverage of its 90% sets is 0 at θ = 0.1 and nominal from about 0.11
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 4, 20)

    def draw(n):
        theta = rng.uniform(0.1, 3, (n, 1))
        return theta, np.exp(-theta * times) + rng.normal(0, 0.05, (n, 20))

    theta, x = draw(20_000)
    regressor = HistGradientBoostingRegressor(random_state=seed).fit(x, theta[:, 0])
    calibrator = fab.Calibrator(
        fab.Waldo.from_moments(regressor.predict), levels=0.9, random_state=rng
    )
    _, messages = _caught(lambda: calibrator.fit(*draw(20_000)))
    assert len(messages) == 1
    low, high = calibrator._misfit.bounds[0]
    assert low < 0.102
    assert high < 0.13
