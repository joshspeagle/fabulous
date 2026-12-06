import pickle
import warnings

import numpy as np
import pytest

import fabulous as fab

MODEL = fab.examples.Heteroscedastic(1)


def _squared_distance(x, theta):
    return ((x - theta) ** 2)[:, 0]


STATISTIC = fab.Statistic(_squared_distance)
THETA = MODEL.prior.sample(4000, rng=0)
X = MODEL.simulate(THETA, rng=1)
# well inside the calibration θ, so that no extrapolation or boundary warning fires
GRID = fab.Grid.regular([-4, 4], 401)
OBSERVED = np.array([[-1.0], [0.0], [0.5]])
LEVELS = [0.68, 0.9]
LINE = fab.Grid.regular([0, 30], 31)


def _fit(method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.CalibrationWarning)  # the budget warning
        return fab.Calibrator(STATISTIC, method=method, levels=LEVELS).fit(THETA, X, rng=2)


@pytest.fixture(scope="module", params=["quantile", "conformal"])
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
    sets = calibrator.confidence_sets(OBSERVED, GRID, LEVELS)
    t = STATISTIC.grid(OBSERVED, GRID.points)
    if calibrator.method == "quantile":
        expected = t[:, None, :] <= calibrator.critical_values(GRID.points, LEVELS).T[None]
    else:
        p = calibrator.pvalues(OBSERVED, GRID).values
        np.testing.assert_array_equal(sets.pvalues.values, p)
        expected = p[:, None, :] > 1 - np.array(LEVELS)[None, :, None]
    np.testing.assert_array_equal(sets.mask, expected)
    assert sets.mask.any(axis=-1).all() and not sets.mask.all(axis=-1).any()


def test_several_levels_in_one_call_equal_separate_calls_and_are_nested(calibrator):
    sets = calibrator.confidence_sets(OBSERVED, GRID, LEVELS)
    for column, level in enumerate(LEVELS):
        alone = calibrator.confidence_sets(OBSERVED, GRID, level)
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
        sets = calibrator.confidence_sets(x, coarse, LEVELS)
    inside = sets.contains(fine)
    t = STATISTIC.paired(x, fine)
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
        calibrator.pvalues(OBSERVED, GRID)


def test_contains_needs_sets_from_a_calibrator_and_one_theta_per_observation(calibrator):
    with pytest.raises(TypeError, match="not built by a calibrator"):
        _sets(_between(5, 25)).contains([[1.0]])
    sets = calibrator.confidence_sets(OBSERVED, GRID, LEVELS)
    with pytest.raises(ValueError, match="one row per observation, 3"):
        sets.contains([[0.0]])


def test_volume_empty_and_full_of_hand_built_masks():
    sets = _sets(np.stack([_between(5, 25), np.zeros(31, bool), np.ones(31, bool)]))
    # a share of the points times the length of the bounds, 30
    np.testing.assert_allclose(sets.volume[:, 0], [21 / 31 * 30, 0, 30])
    np.testing.assert_array_equal(sets.empty[:, 0], [False, True, False])
    np.testing.assert_array_equal(sets.full[:, 0], [False, False, True])
    weighted = fab.Grid(LINE.points, weights=np.arange(31.0))
    expected = np.arange(5.0, 26).sum() / np.arange(31.0).sum()
    np.testing.assert_allclose(_sets(_between(5, 25), weighted).volume, [[expected]])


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


@pytest.mark.parametrize(
    ("low", "high", "message"),
    [
        (5, 25, None),
        (0, 20, "touch the grid's boundary"),
        (0, 30, "cover the whole grid"),
        (14, 16, "fewer than 10 grid spacings"),
    ],
)
def test_each_grid_warning_fires_on_its_case_and_not_otherwise(low, high, message):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fab.ConfidenceSets(_between(low, high)[None, None, :], LINE, 0.9)
    assert [(w.category, message in str(w.message)) for w in caught] == (
        [] if message is None else [(fab.GridWarning, True)]
    )


def test_grid_warnings_name_the_line_of_the_users_call(calibrator):
    with pytest.warns(fab.GridWarning, match="touch the grid's boundary") as caught:
        calibrator.confidence_sets(OBSERVED, fab.Grid.regular([-0.5, 4], 451), 0.9)
    assert {w.filename for w in caught} == {__file__}


def test_sets_survive_pickle_with_their_membership(calibrator):
    sets = calibrator.confidence_sets(OBSERVED, GRID, LEVELS)
    restored = pickle.loads(pickle.dumps(sets))
    np.testing.assert_array_equal(restored.mask, sets.mask)
    theta = np.array([[-1.2], [0.4], [1.9]])
    np.testing.assert_array_equal(restored.contains(theta), sets.contains(theta))


def test_indexing_keeps_the_observation_axis_and_the_membership(calibrator):
    sets = calibrator.confidence_sets(OBSERVED, GRID, LEVELS)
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
