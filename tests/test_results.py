import pickle
import warnings

import numpy as np
import pytest

import fabulous as fab
from fabulous import _arrays
from fabulous.calibration.backends import NeuralQuantile

MODEL = fab.examples.Heteroscedastic(1)


def _squared_distance(theta, x):
    return ((x - theta) ** 2)[:, 0]


STATISTIC = fab.Statistic(_squared_distance)
THETA = MODEL.prior.sample(4000, rng=0)
X = MODEL.simulate(THETA, rng=1)
# well inside the calibration θ, so that no extrapolation or boundary warning fires
GRID = fab.Grid.regular([-4, 4], 401)
OBSERVED = np.array([[-1.0], [0.0], [0.5]])
LEVELS = [0.68, 0.9]
# the default network in a twentieth of its steps: the sets, not the learner, are under test
QUICK = NeuralQuantile(epochs=5)
LINE = fab.Grid.regular([0, 30], 31)


def _fit(method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # the budget warning
        quick = {"estimator": QUICK} if method in ("quantile", "quantile_conformal") else {}
        calibrator = fab.Calibrator(
            STATISTIC, method=method, levels=LEVELS, **quick, random_state=2
        )
        return calibrator.fit(THETA, X)


@pytest.fixture(scope="module", params=["quantile", "marginal_conformal", "partition"])
def calibrator(request):
    return _fit(request.param)


def _sets(mask, grid=LINE):
    # one set at level 0.9, or (n, 1, m) sets, from a mask
    mask = np.asarray(mask)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)
        return fab.ConfidenceSets(mask.reshape(-1, 1, mask.shape[-1]), grid, 0.9)


def _between(low, high, grid=LINE):
    return (grid.points[:, 0] >= low) & (grid.points[:, 0] <= high)


def test_sets_equal_the_brute_force_comparison_of_statistic_and_calibrator(calibrator):
    sets = calibrator.confidence_sets(GRID, OBSERVED, LEVELS)
    t = STATISTIC.grid(GRID.points, OBSERVED)
    if calibrator.method == "quantile":
        expected = t[:, None, :] <= calibrator.critical_values(GRID.points, LEVELS).T[None]
    else:
        p = calibrator.pvalues(GRID, OBSERVED).values
        np.testing.assert_array_equal(sets.pvalues.values, p)
        expected = p[:, None, :] > 1 - np.array(LEVELS)[None, :, None]
    np.testing.assert_array_equal(sets.mask, expected)
    assert sets.mask.any(axis=-1).all() and not sets.mask.all(axis=-1).any()


def test_several_levels_in_one_call_equal_separate_calls_and_are_nested(calibrator):
    sets = calibrator.confidence_sets(GRID, OBSERVED, LEVELS)
    for column, level in enumerate(LEVELS):
        alone = calibrator.confidence_sets(GRID, OBSERVED, level)
        np.testing.assert_array_equal(sets.mask[:, column], alone.mask[:, 0])
        np.testing.assert_array_equal(sets.at(level).mask, alone.mask)
    assert (sets.mask[:, 0] <= sets.mask[:, 1]).all()


def test_contains_evaluates_the_calibrator_at_theta_not_at_the_nearest_grid_point(calibrator):
    # many copies of one observation, each asked about one θ of a fine scan
    fine = np.linspace(-2, 2, 801)[:, None]
    x = np.zeros_like(fine)
    coarse = fab.Grid.regular([-4, 4], 17)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)  # too coarse, on purpose
        sets = calibrator.confidence_sets(coarse, x, LEVELS)
    inside = sets.contains(fine)
    t = STATISTIC.paired(fine, x)
    if calibrator.method == "quantile":
        expected = t[:, None] <= calibrator.critical_values(fine, LEVELS)
    else:
        p = calibrator._method.pvalues(t, fine)
        expected = p[:, None] > 1 - np.array(LEVELS)
    np.testing.assert_array_equal(inside, expected)
    nearest = sets.mask[np.arange(len(fine)), :, np.abs(fine - coarse.points.T).argmin(axis=1)]
    assert (inside != nearest).any()  # the set's edges fall between grid points


def test_pvalues_of_a_quantile_calibrator_raise_naming_the_methods_that_give_them(calibrator):
    if calibrator.method != "quantile":
        pytest.skip("only a quantile calibrator lacks p-values")
    with pytest.raises(TypeError, match='use method="pvalue"'):
        calibrator.pvalues(GRID, OBSERVED)


def test_contains_needs_sets_from_a_calibrator_and_one_theta_per_observation(calibrator):
    with pytest.raises(TypeError, match="not built by a calibrator"):
        _sets(_between(5, 25)).contains([[1.0]])
    sets = calibrator.confidence_sets(GRID, OBSERVED, LEVELS)
    with pytest.raises(ValueError, match="one row per observation, 3"):
        sets.contains([[0.0]])


def test_volume_empty_and_full_of_hand_built_masks():
    sets = _sets(np.stack([_between(5, 25), np.zeros(31, bool), np.ones(31, bool)]))
    # cells of width 1, halved at the bounds: the whole grid has the bounds' length, 30
    np.testing.assert_allclose(sets.volume[:, 0], [21, 0, 30])
    np.testing.assert_allclose(_sets(_between(0, 6)).volume, [[6.5]])
    np.testing.assert_array_equal(sets.empty[:, 0], [False, True, False])
    np.testing.assert_array_equal(sets.full[:, 0], [False, False, True])
    weighted = fab.Grid(LINE.points, weights=np.arange(31.0))
    expected = np.arange(5.0, 26).sum() / np.arange(31.0).sum()
    np.testing.assert_allclose(_sets(_between(5, 25), weighted).volume, [[expected]])


def test_volume_does_not_change_with_the_blocks_it_is_summed_in(monkeypatch):
    mask = np.random.default_rng(0).uniform(size=(7, 31)) < 0.5
    grid = fab.Grid(LINE.points, weights=np.random.default_rng(1).uniform(size=31))
    sets = _sets(mask, grid)
    monkeypatch.setattr(_arrays, "BLOCK_ENTRIES", 2 * len(grid))  # two observations each
    np.testing.assert_array_equal(sets.volume, mask[:, None] @ grid.weights)
    assert sets[:0].volume.shape == (0, 1)


def test_intervals_are_the_outer_projection_clipped_to_the_bounds():
    grid = fab.Grid.regular([[0, 30], [0, 1]], [31, 3])
    mask = (grid.points[:, 0] <= 12) & (grid.points[:, 1] == 0.5)
    np.testing.assert_array_equal(_sets(mask, grid).intervals()[0, 0], [[0, 12.5], [0.25, 0.75]])
    assert np.isnan(_sets(np.zeros(31, bool)).intervals()).all()
    irregular = fab.Grid(LINE.points**2)
    with pytest.warns(fab.GridWarning, match="inner projection"):
        np.testing.assert_array_equal(
            _sets(_between(4, 16, irregular), irregular).intervals()[0, 0], [[4, 16]]
        )


NONNEGATIVE = fab.Grid.regular([0, 30], 31, support=[0, np.inf])  # θ ≥ 0
WHOLE = fab.Grid.regular([0, 30], 31, support=[0, 30])  # the grid spans every θ


@pytest.mark.parametrize(
    ("low", "high", "grid", "message"),
    [
        (5, 25, LINE, None),
        (0, 20, LINE, "touch the grid's boundary"),
        (0, 30, LINE, "cover the whole grid"),
        (14, 16, LINE, "fewer than 10 grid spacings"),
        (0, 20, NONNEGATIVE, None),
        (10, 30, NONNEGATIVE, "touch the grid's boundary"),
        (0, 30, NONNEGATIVE, "cover the whole grid"),
        (0, 30, WHOLE, None),
    ],
)
def test_each_grid_warning_fires_on_its_case_and_not_otherwise(low, high, grid, message):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fab.ConfidenceSets(_between(low, high, grid)[None, None, :], grid, 0.9)
    assert [(w.category, message in str(w.message)) for w in caught] == (
        [] if message is None else [(fab.GridWarning, True)]
    )


def test_only_the_bounds_outside_the_support_warn_in_two_dimensions():
    # θ₁ ≥ 0 closes the lower bound of the first axis only
    grid = fab.Grid.regular([[0, 30], [0, 30]], 31, support=[[0, np.inf], [-np.inf, np.inf]])
    first, second = grid.points.T
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reaches_first = (first <= 25) & (np.abs(second - 15) <= 10)  # θ₁ = 0 only
        fab.ConfidenceSets(reaches_first[None, None, :], grid, 0.9)
    assert caught == []
    with pytest.warns(fab.GridWarning, match="1 of 1 sets touch the grid's boundary"):
        reaches_second = (np.abs(first - 15) <= 10) & (second <= 20)  # θ₂ = 0 only
        fab.ConfidenceSets(reaches_second[None, None, :], grid, 0.9)


def test_grid_warnings_name_the_line_of_the_users_call(calibrator):
    with pytest.warns(fab.GridWarning, match="touch the grid's boundary") as caught:
        calibrator.confidence_sets(fab.Grid.regular([-0.5, 4], 451), OBSERVED, 0.9)
    assert {w.filename for w in caught} == {__file__}


def test_sets_survive_pickle_with_their_membership(calibrator):
    sets = calibrator.confidence_sets(GRID, OBSERVED, LEVELS)
    restored = pickle.loads(pickle.dumps(sets))
    np.testing.assert_array_equal(restored.mask, sets.mask)
    theta = np.array([[-1.2], [0.4], [1.9]])
    np.testing.assert_array_equal(restored.contains(theta), sets.contains(theta))


def test_indexing_keeps_the_observation_axis_and_the_membership(calibrator):
    sets = calibrator.confidence_sets(GRID, OBSERVED, LEVELS)
    one = sets[1]
    assert one.mask.shape == (1, 2, 401) and len(one) == 1
    np.testing.assert_array_equal(one.mask, sets.mask[1:2])
    np.testing.assert_array_equal(one.contains([[0.3]]), sets.contains([[0.0], [0.3], [0.0]])[1:2])
    np.testing.assert_array_equal(one.points(0, 0.9), GRID.points[sets.mask[1, 1]])
    with pytest.raises(ValueError, match=r"level 0\.5 is not among"):
        sets.at(0.5)


def test_inputs_are_validated_and_not_modified():
    values = np.full((2, 31), 0.5)
    with pytest.raises(ValueError, match=r"shape \(n, 31\)"):
        fab.PValues(values[:, :5], LINE)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        fab.PValues(values + 1, LINE)
    with pytest.raises(ValueError, match=r"shape \(n, 1, 31\)"):
        fab.ConfidenceSets(np.ones((2, 31), bool), LINE, 0.9)
    pvalues = fab.PValues(values, LINE)
    values[:] = 0
    assert (pvalues.values == 0.5).all() and not pvalues.values.flags.writeable


def test_a_pvalue_equal_to_alpha_is_rejected_although_one_minus_the_level_is_below_it():
    # 1 − 0.9 and 1 − 0.68 fall just below 0.1 and 0.32 in floating point
    sets = fab.PValues([[0.1, 0.32, 0.1000001]], fab.Grid([[0.0], [1.0], [2.0]]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)
        mask = sets.sets([0.9, 0.68]).mask
    np.testing.assert_array_equal(mask, [[[False, True, True], [False, False, False]]])


def test_contains_answers_for_the_calibration_that_built_the_sets(calibrator):
    calibrator = pickle.loads(pickle.dumps(calibrator))  # refitted below
    x = OBSERVED.copy()
    sets = calibrator.confidence_sets(GRID, x, LEVELS)
    theta = np.array([[-1.2], [0.4], [1.9]])
    before = sets.contains(theta)
    x[:] = 100.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator.fit_statistics(THETA, 0.001 * STATISTIC.paired(THETA, X))
    np.testing.assert_array_equal(sets.contains(theta), before)


def test_a_selection_of_no_sets_is_empty_not_an_error(calibrator):
    sets = calibrator.confidence_sets(GRID, OBSERVED, LEVELS)
    none = sets[sets.full[:, 0]]
    assert len(none) == 0 and none.mask.shape == (0, 2, 401)


def test_a_set_of_exactly_ten_spacings_is_not_coarse_wherever_it_lies():
    grid = fab.Grid.regular([0, 1], 101)
    masks = np.stack([np.isin(np.arange(101), np.arange(s, s + 11)) for s in range(1, 90)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fab.ConfidenceSets(masks[:, None, :], grid, 0.9)
    assert not [w for w in caught if "spacings" in str(w.message)]


def test_a_quantile_level_that_was_not_fitted_raises_before_the_statistic_is_evaluated():
    def refuse(theta, x):
        raise AssertionError("the statistic was evaluated")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator = fab.Calibrator(fab.Statistic(refuse), levels=0.9).fit_statistics(
            THETA, STATISTIC.paired(THETA, X)
        )
    with pytest.raises(ValueError, match=r"level 0\.95 was not fitted"):
        calibrator.confidence_sets(GRID, OBSERVED, 0.95)


def test_the_constructor_refuses_a_mask_that_is_not_bool_and_foreign_pvalues():
    with pytest.raises(TypeError, match="mask must be an array of bool"):
        fab.ConfidenceSets(np.full((1, 1, 31), 0.5), LINE, 0.9)
    pvalues = fab.PValues(np.full((2, 31), 0.5), LINE)
    with pytest.raises(ValueError, match="one row per observation, 1"):
        fab.ConfidenceSets(np.ones((1, 1, 31), bool), LINE, 0.9, pvalues=pvalues)
    with pytest.raises(TypeError, match=r"pvalues must be a fab\.PValues"):
        fab.ConfidenceSets(np.ones((2, 1, 31), bool), LINE, 0.9, pvalues=pvalues.values)


def _count(theta, x):
    return x[:, 0] + 0 * theta[:, 0]


COUNT = fab.Statistic(_count, discrete=True)
TWO = fab.Grid([[0.0], [1.0]])


def test_randomized_conformal_pvalues_split_the_ties_with_one_draw_per_observation():
    # t = 1, 2, 2, 3: at 2, #{tᵢ > 2} = 1 and 1 + #{tᵢ ≥ 2} = 4, out of n + 1 = 5
    calibrator = fab.Calibrator(COUNT, method="marginal_conformal")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)
        calibrator.fit_statistics(np.linspace(0, 1, 4), np.array([1.0, 2.0, 2.0, 3.0]))
    fixed = calibrator.pvalues(TWO, [[2.0], [2.0]]).values
    randomized = calibrator.pvalues(TWO, [[2.0], [2.0]], randomize=True, rng=0).values
    u = np.random.default_rng(0).random(2)[:, None]
    np.testing.assert_allclose(fixed, 0.8)
    np.testing.assert_allclose(randomized, np.broadcast_to(0.2 + 0.6 * u, (2, 2)))


@pytest.mark.parametrize("method", ["quantile", "pvalue"])
def test_randomize_is_refused_by_the_methods_that_estimate_their_pvalues(method):
    with pytest.raises(TypeError, match=f'not for "{method}"'):
        _fit(method).confidence_sets(GRID, OBSERVED, LEVELS, randomize=True)


def test_randomize_must_be_a_bool(calibrator):
    with pytest.raises(TypeError, match="randomize must be True or False"):
        calibrator.confidence_sets(GRID, OBSERVED, LEVELS, randomize="no")


def test_randomized_sets_are_reproducible_and_contains_agrees_with_their_mask(calibrator):
    if calibrator.method == "quantile":
        pytest.skip("a quantile calibrator refuses randomize")
    sets = calibrator.confidence_sets(GRID, OBSERVED, LEVELS, randomize=True, rng=4)
    again = calibrator.confidence_sets(GRID, OBSERVED, LEVELS, randomize=True, rng=4)
    np.testing.assert_array_equal(sets.mask, again.mask)
    # at the grid points, contains uses each observation's own draw, as the mask did
    edges = np.flatnonzero(np.diff(sets.mask[0, 0].astype(int)))
    for column in [*edges, *(edges + 1), 200]:
        theta = np.repeat(GRID.points[[column]], len(OBSERVED), axis=0)
        np.testing.assert_array_equal(sets.contains(theta), sets.mask[:, :, column])
        np.testing.assert_array_equal(sets[1].contains(theta[:1]), sets.mask[1:2, :, column])
