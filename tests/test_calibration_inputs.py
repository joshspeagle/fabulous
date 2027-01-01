"""Inputs of inference that do not match the calibration, and the messages that say what to
change."""

import copy
import pickle
import warnings

import numpy as np
import pytest
import torch

import fabulous as fab

try:
    from pandas import DataFrame
except ImportError:

    class DataFrame:
        # what the package uses of a data frame
        def __init__(self, values, columns):
            self.values, self.columns = np.asarray(values), columns

        def __array__(self, dtype=None, copy=None):
            return np.array(self.values, dtype)


RNG = np.random.default_rng(0)
THETA = RNG.uniform(-3, 3, (400, 2))
# 5 draws of 2 coordinates in each observation
X = THETA[:, None] + RNG.normal(size=(400, 5, 2))
GRID = fab.Grid.regular([[-4, 4], [-4, 4]], 9)


def _mean_distance(theta, x):
    # accepts any number of draws, and any observation at all, as a summary may
    means = np.asarray(x).reshape(len(x), -1, 1).mean(axis=1)
    return ((means - theta) ** 2).sum(axis=1)


def _refuses_nan(theta, x):
    bad = ~np.isfinite(x).reshape(len(x), -1).all(axis=1)
    if bad.any():
        raise ValueError(f"x must be finite; rows {np.flatnonzero(bad).tolist()}")
    return _mean_distance(theta, x)


STATISTIC = fab.Statistic(_mean_distance)


def _fit(theta=THETA, x=X, statistic=STATISTIC, **options):
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=0.9)
    return calibrator.fit(theta, x, **options)


@pytest.mark.parametrize(
    ("x", "message"),
    [
        (X[0], r"must have shape \(n, 5, 2\).*got \(5, 2\); pass one observation as x\[None\]"),
        (X[:, :3], r"got \(400, 3, 2\); .* of shape \(5, 2\) alone, .* another number of draws"),
        (X[..., 0], r"\(n, 5, 2\).*got \(400, 5\); .* of shape \(5, 2\) alone"),
        (torch.as_tensor(X[0]), r"pass one observation as x\[None\]"),
        (0.5, r"x must have shape \(n, \*event_shape\).*got \(\); one observation keeps an axis"),
    ],
)
def test_an_observation_of_another_shape_raises_wherever_x_is_given(x, message):
    calibrator = _fit()
    assert calibrator.event_shape_ == (5, 2)
    for call in (
        lambda: calibrator.confidence_sets(GRID, x),
        lambda: calibrator.pvalues(GRID, x),
        lambda: calibrator.contains(THETA[: len(x) if np.ndim(x) else 1], x),
    ):
        with pytest.raises(ValueError, match=message):
            call()


def test_statistics_computed_elsewhere_record_no_observation_shape():
    calibrator = fab.Calibrator(STATISTIC, method="marginal_conformal", levels=0.9)
    calibrator.fit_statistics(THETA, STATISTIC.paired(THETA, X))
    assert calibrator.event_shape_ is None
    assert calibrator.contains(THETA[:7] + 0.01, X[:7, :3]).shape == (7,)


@pytest.mark.parametrize("column", [True, False])
def test_one_number_for_each_observation_is_read_as_a_column_or_not(column):
    # without a common form, (n, 1) − (n,) broadcasts to (n, n) and pairs xᵢ with every θ
    def distance(theta, x):
        return ((x - theta) ** 2)[:, 0] if column else (x - theta[:, 0]) ** 2

    theta, x = THETA[:, :1], THETA[:, 0] + X[:, 0, 0]
    given, other = (x[:, None], x) if column else (x, x[:, None])
    calibrator = _fit(theta[:300], given[:300], fab.Statistic(distance))
    inside = calibrator.contains(theta[300:], given[300:])
    np.testing.assert_array_equal(calibrator.contains(theta[300:], other[300:]), inside)
    assert 0 < inside.mean() < 1
    grid = fab.Grid.regular([-6, 6], 61)
    np.testing.assert_array_equal(
        calibrator.confidence_sets(grid, other[300:]).mask,
        calibrator.confidence_sets(grid, given[300:]).mask,
    )


def test_exchanged_columns_of_a_data_frame_raise_naming_both_orders():
    calibrator = _fit(DataFrame(THETA, columns=["a", "b"]))
    assert calibrator.feature_names_in_.tolist() == ["a", "b"]
    sets = calibrator.confidence_sets(GRID, X[:3])  # unnamed, so without a warning
    exchanged = DataFrame(THETA[:3, ::-1], columns=["b", "a"])
    names = fab.Grid.regular([[-4, 4], [-4, 4]], 9, names=["b", "a"])
    for name, call in [
        ("theta", lambda: calibrator.critical_values(exchanged)),
        ("theta", lambda: calibrator.contains(exchanged, X[:3])),
        ("theta", lambda: sets.contains(exchanged)),
        ("grid", lambda: calibrator.confidence_sets(names, X[:3])),
        ("grid", lambda: calibrator.pvalues(exchanged, X[:3])),
        ("grid", lambda: calibrator.pvalues(fab.Grid(exchanged), X[:3])),
    ]:
        message = rf"{name} has the names \['b', 'a'\].* \['a', 'b'\]; pass those, in that order"
        with pytest.raises(ValueError, match=message):
            call()
    with pytest.raises(ValueError, match=r"\['a', 'c'\].*\['a', 'b'\]"):
        calibrator.confidence_sets(fab.Grid(THETA, names=["a", "c"]), X[:3])
    with pytest.raises(ValueError, match=r"\['c', 'd'\].*\['a', 'b'\]"):
        calibrator.critical_values(DataFrame(THETA[:3], columns=["c", "d"]))
    ordered = calibrator.critical_values(DataFrame(THETA[:3], columns=["a", "b"]))
    np.testing.assert_array_equal(ordered, calibrator.critical_values(THETA[:3]))


def test_a_grid_whose_names_are_labels_for_a_plot_passes():
    calibrator = _fit(DataFrame(THETA, columns=["mu", "T"]))
    labeled = fab.Grid(GRID.points, names=[r"$\mu$", "T (kK)"])
    np.testing.assert_array_equal(
        calibrator.pvalues(labeled, X[:2]).values, calibrator.pvalues(GRID, X[:2]).values
    )


def test_a_nuisance_grid_with_exchanged_columns_raises_at_fit():
    # the maximum over ν would be taken at wrong values without a message
    theta = DataFrame(np.hstack([THETA[:, :1], THETA[:, ::-1]]), columns=["mu", "nu", "eta"])
    points = fab.Grid.regular([[-3, 3], [0, 1]], 3).points

    def cutoffs(grid, parameters=theta):
        calibrator = fab.Calibrator(
            STATISTIC, method="partition", levels=0.9, nuisance_grid=grid, random_state=0
        )
        t = THETA[:, 1] ** 2  # a law that depends on ν alone
        return calibrator.fit_statistics(parameters, t).critical_values([[0.0], [1.0]])

    expected = cutoffs(points)
    for columns in (["eta", "nu"], ["nu", "other"]):
        for grid in (DataFrame(points, columns=columns), fab.Grid(points, names=columns)):
            calibrator = fab.Calibrator(STATISTIC, method="partition", nuisance_grid=grid)
            message = rf"nuisance_grid has the names \{columns}.* \['nu', 'eta'\]"
            with pytest.raises(ValueError, match=message):
                calibrator.fit(theta, X)
            with pytest.raises(ValueError, match=message):
                cutoffs(grid)
    # ν before the parameters of interest, where the grid has the name of one of them
    first = theta.values[:, [1, 2, 0]]
    with pytest.raises(ValueError, match=r"nuisance_grid has the names \['nu', 'eta'\]"):
        cutoffs(
            DataFrame(points, columns=["nu", "eta"]),
            DataFrame(first, columns=["nu", "eta", "mu"]),
        )
    # the names of θ, labels for a plot, or no names on one side
    for grid in (
        DataFrame(points, columns=["nu", "eta"]),
        fab.Grid(points, names=["nu", "eta"]),
        fab.Grid(points, names=[r"$\nu$", r"$\eta$"]),
    ):
        np.testing.assert_array_equal(cutoffs(grid), expected)
    exchanged = fab.Grid(points, names=["eta", "nu"])
    np.testing.assert_array_equal(cutoffs(exchanged, theta.values), expected)


def test_a_missing_grid_or_parameter_raises_naming_it():
    calibrator = _fit()
    for name, call in [
        ("grid", lambda: calibrator.confidence_sets(None, X[:3])),
        ("grid", lambda: calibrator.pvalues(None, X[:3])),
        ("theta", lambda: calibrator.critical_values(None)),
        ("theta", lambda: calibrator.fit(None, X)),
    ]:
        with pytest.raises(TypeError, match=rf"{name} must be parameter values.*got None"):
            call()


def test_exchanged_columns_of_the_observations_raise():
    x = X.mean(axis=1)
    calibrator = _fit(x=DataFrame(x, columns=["u", "v"]))
    exchanged = DataFrame(x[:3, ::-1], columns=["v", "u"])
    message = r"x has the names \['v', 'u'\].*\['u', 'v'\]"
    with pytest.raises(ValueError, match=message):
        calibrator.contains(THETA[:3] + 0.01, exchanged)
    with pytest.raises(ValueError, match=message):
        calibrator.confidence_sets(GRID, exchanged)
    calibrator.confidence_sets(GRID, DataFrame(x[:3], columns=["u", "v"]))
    calibrator.confidence_sets(GRID, x[:3])


def test_a_refit_without_names_drops_those_of_the_fit_before():
    calibrator = _fit(DataFrame(THETA, columns=["a", "b"])).fit(THETA, X)
    assert not hasattr(calibrator, "feature_names_in_")
    calibrator.critical_values(DataFrame(THETA[:3], columns=["b", "a"]))
    # columns whose names are not strings are unnamed, as in scikit-learn
    assert not hasattr(_fit(DataFrame(THETA, columns=[0, 1])), "feature_names_in_")


def test_names_are_compared_for_the_parameters_of_interest_alone():
    parameters = np.column_stack([THETA, X[:, 0, 0]])
    calibrator = fab.Calibrator(STATISTIC, method="partition", levels=0.9, nuisance="average")
    calibrator.fit(DataFrame(parameters, columns=["a", "b", "nu"]), X, theta_dim=2)
    assert calibrator.n_features_in_ == 3
    calibrator.critical_values(DataFrame(THETA[:3], columns=["a", "b"]))
    with pytest.raises(ValueError, match=r"\['b', 'a'\].*\['a', 'b'\]; pass"):
        calibrator.critical_values(DataFrame(THETA[:3], columns=["b", "a"]))
    with pytest.raises(ValueError, match=r"\(n, 2\).*\(3, 3\); leave out the last 1, the nuis"):
        calibrator.critical_values(parameters[:3])


def test_a_grid_takes_the_distinct_column_names_of_a_data_frame():
    points = DataFrame(THETA, columns=["a", "b"])
    assert fab.Grid(points).names == ("a", "b")
    assert fab.Grid(points, names=["c", "d"]).names == ("c", "d")
    repeated = DataFrame(THETA, columns=["a", "a"])
    assert fab.Grid(repeated).names is None
    assert _fit().pvalues(repeated, X[:1]).grid.names is None


def test_a_grid_without_names_takes_those_of_the_calibration_in_the_sets_and_p_values():
    calibrator = _fit(DataFrame(THETA, columns=["a", "b"]))
    unnamed, plain = _fit(), fab.Grid.sample(lambda m, rng: rng.normal(size=(m, 2)), 20, rng=0)
    for grid in (GRID, plain, GRID.points):
        pvalues = calibrator.pvalues(grid, X[:2])
        assert pvalues.grid.names == ("a", "b")
        assert calibrator.confidence_sets(grid, X[:2]).grid.names == ("a", "b")
        # nothing else differs, and the grid given has no names still
        without = unnamed.confidence_sets(grid, X[:2])
        assert without.grid.names is None
        np.testing.assert_array_equal(pvalues.values, without.pvalues.values)
        np.testing.assert_array_equal(pvalues.sets(0.9).volume, without.volume)
    assert GRID.names is None
    labels = fab.Grid(GRID.points, names=["$a$", "$b$"])
    assert calibrator.confidence_sets(labels, X[:2]).grid.names == ("$a$", "$b$")
    repeated = _fit(DataFrame(THETA, columns=["a", "a"]))
    assert repeated.confidence_sets(GRID, X[:2]).grid.names is None


def _diagnosis(theta, **options):
    calibrator = _fit(DataFrame(THETA, columns=["a", "b"]))
    x = theta[:, None] + np.random.default_rng(2).normal(size=(len(theta), 5, 2))
    return fab.diagnose(calibrator, theta, x, n_boot=0, rng=3, **options)


@pytest.mark.filterwarnings("ignore::fabulous.FabulousWarning")
def test_the_reports_and_panels_of_a_diagnosis_have_one_set_of_names():
    theta = np.random.default_rng(1).uniform(-2, 2, (200, 2))
    grid = fab.Grid.regular([[-6, 6]] * 2, 25, names=["A", "B"])
    where = fab.Grid(theta[:50], names=["α", "β"])
    for options, names in (
        ({"grid": fab.Grid(grid.points)}, ("a", "b")),
        ({"grid": grid}, ("A", "B")),
        ({"grid": grid, "report_grid": where}, ("α", "β")),
        ({"grid": grid, "axes": [1]}, ("B",)),
        ({"axes": "b"}, ("b",)),
    ):
        diagnosis = _diagnosis(theta, **options)
        reports = [diagnosis.coverage[0.9], *(diagnosis.power or {}).values()]
        assert {report.names for report in reports} == {names}
        panels = diagnosis.plot()[: len(reports)]
        assert {ax.get_xlabel() for ax in panels} == {names[0]}


def test_a_report_grid_with_the_name_of_another_parameter_raises():
    theta = np.random.default_rng(1).uniform(-2, 2, (200, 2))
    x = theta[:, None] + np.random.default_rng(2).normal(size=(200, 5, 2))
    frame, options = DataFrame(theta, columns=["a", "b"]), {"n_boot": 0, "rng": 0}
    calibrator = _fit(DataFrame(THETA, columns=["a", "b"]))
    sets = calibrator.confidence_sets(fab.Grid.regular([[-9, 9]] * 2, 73), x)
    for estimate, name in (
        (lambda where, axes: calibrator.coverage(theta, x, grid=where, axes=axes), "grid"),
        (
            lambda where, axes: calibrator.power(sets.grid, theta, x, report_grid=where, axes=axes),
            "report_grid",
        ),
        (
            lambda where, axes: fab.diagnose(calibrator, theta, x, report_grid=where, axes=axes),
            "report_grid",
        ),
        (lambda where, axes: fab.coverage(sets, theta, grid=where, axes=axes), "grid"),
        (lambda where, axes: fab.power(sets, theta, grid=where, axes=axes), "grid"),
    ):
        for where, axes, has in ((["b", "a"], None, "'a', 'b'"), (["a"], "b", "'b'")):
            with pytest.raises(ValueError, match=rf"^{name} has the names .* theta have \[{has}\]"):
                estimate(frame[where], axes)
    # names of which the calibration has none are labels
    labels = fab.Grid(theta[:, [1]], names=["$b$"])
    assert calibrator.coverage(theta, x, grid=labels, axes="b", **options).names == ("$b$",)


def test_a_parameter_with_the_name_of_a_column_of_the_table_takes_another_from_the_grid():
    calibrator = _fit(DataFrame(THETA, columns=["level", "b"]))
    with pytest.raises(ValueError, match=r"\['level'\] .*; give the grid other names for all"):
        calibrator.confidence_sets(GRID, X[:2]).to_frame()
    pytest.importorskip("pandas")
    named = fab.Grid(GRID.points, names=["λ", "β"])
    table = calibrator.confidence_sets(named, X[:2]).to_frame()
    assert list(table.columns) == ["observation", "level", "λ", "β"]


def test_the_plot_of_p_values_names_its_regions_by_the_column_of_a_data_frame():
    import matplotlib

    matplotlib.use("Agg")
    theta = DataFrame(THETA[:, :1], columns=["mass"])
    for options, name in (({}, "mass"), ({"name": "m"}, "m")):
        labels = fab.plot.pvalues_at(np.linspace(0, 1, 400), theta, **options)
        labels = labels.get_legend_handles_labels()[1]
        assert sum(label.startswith(f"{name} from") for label in labels) == 3


def test_axes_are_given_by_index_or_by_the_names_of_the_calibration():
    theta = np.random.default_rng(1).uniform(-2, 2, (200, 2))
    x = theta[:, None] + np.random.default_rng(2).normal(size=(200, 5, 2))
    calibrator = _fit(DataFrame(THETA, columns=["a", "b"]))
    sets = calibrator.confidence_sets(fab.Grid.regular([[-9, 9]] * 2, 73), x)
    options = {"n_boot": 0, "rng": 0}
    for estimate in (
        lambda axes: calibrator.coverage(theta, x, axes=axes, **options),
        lambda axes: calibrator.power(sets.grid, theta, x, axes=axes, **options),
        lambda axes: fab.diagnose(calibrator, theta, x, axes=axes, **options).coverage[0.9],
        lambda axes: fab.coverage(sets, theta, axes=axes, **options),
        lambda axes: fab.power(sets, theta, axes=axes, **options),
    ):
        expected = estimate([1])
        assert (expected.axes, expected.names) == ((1,), ("b",))
        for axes in (1, "b", ["b"], np.array([1]), np.array(1)):
            report = estimate(axes)
            assert (report.axes, report.names) == ((1,), ("b",))
            np.testing.assert_array_equal(report.estimate, expected.estimate)
        with pytest.raises(ValueError, match=r"axes must hold .* 0 to 1, or by name, a, b; got"):
            estimate(["c"])


# --- likely mistakes ---


def test_exchanged_arguments_raise_naming_the_order():
    with pytest.raises(TypeError, match=r"x is a grid; .* as confidence_sets\(grid, x\)"):
        _fit().confidence_sets(X[:3], GRID)
    for x in (X, X.reshape(400, 10)):
        calibrator = _fit(x=x)
        with pytest.raises(ValueError, match=r"shape of the observations, so pass theta before x"):
            calibrator.contains(x, THETA)
        with pytest.raises(ValueError, match=r"shape of the observations, so pass grid before x"):
            calibrator.pvalues(x[:3], GRID.points)


def test_a_pair_in_place_of_a_grid_is_said_to_be_two_values_and_a_list_is_not():
    calibrator = _fit(THETA[:, :1], X[:, 0, :1])
    with pytest.warns(fab.GridWarning, match=r"read as two .* fab\.Grid\.regular\(\(-4, 4\), n\)"):
        assert calibrator.confidence_sets((-4, 4), X[:2, 0, :1]).mask.shape == (2, 1, 2)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", ".*read as two")
        calibrator.confidence_sets([-4, 4], X[:2, 0, :1])
        _fit().confidence_sets((THETA[0], THETA[1]), X[:2])
        # two columns show that two points are meant
        fab.PValues([[0.1, 0.2]], (0, 1))
        fab.ConfidenceSets([[[True, False]]], (0, 1), 0.9)


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")
def test_a_pair_in_place_of_any_grid_gives_one_warning():
    model = fab.examples.GaussianMean()
    theta = np.random.default_rng(0).uniform(-3, 3, (400, 1))
    calibrator = _fit(theta[:300], model.simulate(theta[:300], rng=1))
    theta, x = theta[300:], model.simulate(theta[300:], rng=2)
    covered, wide = calibrator.contains(theta, x), fab.Grid.regular([-30, 30], 601)
    options = {"n_boot": 0, "rng": 0}
    exact = {"n_rep": 2, "rng": 0}
    statistics = np.random.default_rng(3).normal(size=100)
    nuisances = fab.Calibrator(method="partition", levels=0.9)
    for call, name in (
        (lambda pair: calibrator.coverage(theta, x, grid=pair, **options), "the grid"),
        (
            lambda pair: calibrator.power(wide, theta, x, report_grid=pair, **options),
            "report_grid",
        ),
        (lambda pair: fab.coverage(covered, theta, grid=pair, level=0.9, **options), "the grid"),
        (lambda pair: fab.power(np.ones(100), theta, grid=pair, level=0.9, **options), "the grid"),
        (lambda pair: fab.diagnose(calibrator, theta, x, grid=pair, **options), "the grid"),
        (
            lambda pair: fab.diagnose(calibrator, theta, x, report_grid=pair, **options),
            "report_grid",
        ),
        (lambda pair: fab.coverage_exact(calibrator, model.simulate, pair, **exact), "theta"),
        (
            lambda pair: nuisances.set_params(nuisance_grid=pair).fit_statistics(
                np.c_[theta, theta], statistics
            ),
            "nuisance_grid",
        ),
    ):
        for pair, expected in (((-2, 2), 1), ([-2, 2], 0)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                call(pair)
            messages = [each for each in caught if "read as two" in str(each.message)]
            assert len(messages) == expected
            assert all(each.filename == __file__ for each in messages)
            assert all(str(each.message).startswith(f"{name} (-2, 2) is") for each in messages)


def test_a_grid_in_the_place_of_the_level_raises_with_its_keyword():
    for call in (fab.diagnose, fab.Calibrator.coverage):
        with pytest.raises(TypeError, match=r"level must be a number.*got Grid; .* as grid="):
            call(_fit(), THETA[:3] + 0.01, X[:3], GRID)


def test_a_search_in_place_of_a_calibrator_raises_naming_its_best_estimator():
    from sklearn.model_selection import GridSearchCV

    search = GridSearchCV(_fit(), {"method": ["marginal_conformal"]}, cv=2).fit(THETA, X)
    for call in (fab.diagnose, fab.plot.critical_values):
        with pytest.raises(TypeError, match=r"got GridSearchCV; pass its best_estimator_$"):
            call(search, THETA[:3], X[:3])
    fab.diagnose(search.best_estimator_, THETA[:50] + 0.01, X[:50], n_boot=0)


def test_one_parameter_value_without_its_axis_raises_with_the_shape_given():
    with pytest.raises(ValueError, match=r"got shape \(2,\); pass one .* with shape \(1, 2\)"):
        _fit().critical_values([0.0, 1.0])


def test_a_level_that_was_not_fitted_raises_naming_the_fitted_levels():
    estimator = fab.calibration.backends.boosting_quantile(max_iter=5)
    with pytest.warns(fab.CalibrationWarning):  # the budget
        calibrator = fab.Calibrator(STATISTIC, levels=[0.68, 0.95], estimator=estimator)
        calibrator.fit(THETA, X)
    with pytest.raises(ValueError, match=r"level 0\.05 .* confidence levels 0\.68, 0\.95"):
        calibrator.critical_values(THETA, 0.05)


def test_nan_raises_naming_the_observations_that_hold_it():
    calibrator = _fit(statistic=fab.Statistic(_refuses_nan))
    x = X[:3].copy()
    x[1, 0, 0] = np.nan
    message = r"^x must be finite; rows .*; x holds NaN or infinity in observations \[1\]$"
    with pytest.raises(ValueError, match=message):
        calibrator.confidence_sets(GRID, x)
    with pytest.raises(ValueError, match=message):
        calibrator.contains(THETA[:3] + 0.01, x, batch_size=1)
    with pytest.raises(ValueError, match=message):
        calibrator.fit(THETA[:3], x)
    with pytest.raises(ValueError, match=message):
        calibrator.contains(THETA[:3] + 0.01, torch.as_tensor(x))
    with pytest.raises(ValueError, match=r"^batch_size must be a positive integer, got 0$"):
        calibrator.confidence_sets(GRID, x, batch_size=0)
    with pytest.raises(ValueError, match=r"theta must be finite; rows \[0\] hold NaN.*leave them"):
        calibrator.contains([[np.nan, 0.0]], X[:1])


def test_an_error_of_the_statistic_on_finite_observations_is_left_as_it_is():
    def refuses(theta, x):
        if len(x) < 100:
            raise ValueError("too few")
        return _mean_distance(theta, x)

    with pytest.raises(ValueError, match=r"^too few$"):
        _fit(statistic=fab.Statistic(refuses)).contains(THETA[:3] + 0.01, X[:3])


def test_unequal_numbers_of_rows_raise_asking_for_pairs():
    message = "got 3 and 2; pass one observation for each parameter value"
    with pytest.raises(ValueError, match=message):
        _fit().contains(THETA[:3], X[:2])
    with pytest.raises(ValueError, match=message):
        _fit(THETA[:3], X[:2])


def test_a_grid_of_another_dimension_raises_naming_the_parameters():
    with pytest.raises(ValueError, match=r"grid must have shape \(n, 2\).*got shape \(9, 1\)"):
        _fit().confidence_sets(fab.Grid.regular([-4, 4], 9), X[:3])
    with pytest.raises(ValueError, match=r"parameters of interest .*, \['a', 'b'\]"):
        _fit(DataFrame(THETA, columns=["a", "b"])).critical_values(np.zeros((3, 4)))


def test_a_percentage_or_an_alpha_for_a_level_is_named():
    with pytest.raises(ValueError, match=r"in \(0, 1\), such as 0\.95 for 95%.* got 95$"):
        _fit().confidence_sets(GRID, X[:3], 95)
    with pytest.raises(ValueError, match=r"a sequence of numbers, got shape \(1, 2\)"):
        fab.Calibrator(STATISTIC, levels=[[0.68, 0.95]]).fit(THETA, X)
    with pytest.warns(fab.CalibrationWarning, match=r"for α = 0\.05 pass levels=0\.95"):
        fab.Calibrator(STATISTIC, method="marginal_conformal", levels=0.05).fit(THETA, X)


# --- levels ---


def test_a_level_matches_the_fitted_one_up_to_the_rounding_of_its_arithmetic():
    assert 0.7 + 0.2 != 0.9
    estimator = fab.calibration.backends.boosting_quantile(max_iter=5, random_state=0)
    calibrator = fab.Calibrator(STATISTIC, levels=[0.9, 0.7 + 0.2], estimator=estimator)
    with pytest.warns(fab.CalibrationWarning):  # the budget
        calibrator.fit(THETA, X)
    assert len(calibrator.levels_) == 1
    level = calibrator.levels_[0]
    for asked in (0.9, 0.7 + 0.2):
        sets = calibrator.confidence_sets(GRID, X[:2], [asked])
        assert sets.levels.tolist() == [level]
        np.testing.assert_array_equal(
            calibrator.critical_values(THETA[:3], asked), calibrator.critical_values(THETA[:3])
        )
        assert calibrator.contains(THETA[:3] + 0.01, X[:3], asked).shape == (3,)
    with pytest.raises(ValueError, match="was not fitted"):
        calibrator.critical_values(THETA[:3], 0.9 + 1e-9)
    # a method of p-values takes any level, so its sets keep the one asked for
    assert _fit().confidence_sets(GRID, X[:2], 0.7 + 0.2).levels.tolist() == [0.7 + 0.2]


def test_a_float32_level_is_the_decimal_it_was_typed_as():
    level = np.float32(0.9)
    assert float(level) != 0.9
    calibrator = fab.Calibrator(STATISTIC, method="marginal_conformal", levels=level)
    calibrator.fit(THETA, X)
    assert calibrator.levels_.tolist() == [0.9]
    sets = calibrator.confidence_sets(GRID, X[:2], np.array([0.68, 0.9], np.float32))
    assert sets.levels.tolist() == [0.68, 0.9]
    assert sets.at(level).levels.tolist() == sets.at([0.9]).levels.tolist() == [0.9]
    # a float64 level stays as it is, also where it is the value of a float32 number
    assert calibrator.confidence_sets(GRID, X[:2], float(level)).levels.tolist() == [float(level)]


@pytest.mark.parametrize("level", [1 - 1e-13, 1e-13])
def test_a_level_that_rounds_to_zero_or_one_is_refused(level):
    with pytest.raises(ValueError, match="farther than 1e-12 from 0 and 1"):
        _fit().critical_values(THETA[:3], level)
    with pytest.raises(ValueError, match="farther than 1e-12 from 0 and 1"):
        fab.Calibrator(STATISTIC, levels=level).fit(THETA, X)


@pytest.mark.parametrize(
    "theta", [[[1 + 2j, 2]], DataFrame([[1 + 2j, 2]], columns=["a", "b"])], ids=["list", "frame"]
)
def test_complex_numbers_are_refused_in_a_list_or_a_data_frame(theta):
    with pytest.raises(ValueError, match="Complex data not supported: theta is complex"):
        _fit().critical_values(theta)


# --- read-only arrays ---


class Labeled(fab.Grid):
    # with a dictionary beside the slots of Grid
    label = None


def test_a_subclass_of_a_grid_keeps_its_attributes_in_a_copy():
    grid = Labeled(THETA)
    grid.label = "prior"
    restored = copy.deepcopy(grid)
    assert restored.label == "prior"
    np.testing.assert_array_equal(restored.points, grid.points)
    assert not restored.points.flags.writeable


@pytest.mark.parametrize("copied", [lambda value: pickle.loads(pickle.dumps(value)), copy.deepcopy])
def test_read_only_arrays_stay_read_only_through_pickle_and_deepcopy(copied):
    calibrator = _fit()
    grid = fab.Grid(THETA, weights=np.ones(400), names=["a", "b"])
    sets = calibrator.confidence_sets(GRID, X[:2])
    restored, points = copied(sets), copied(grid)
    np.testing.assert_array_equal(restored.mask, sets.mask)
    np.testing.assert_array_equal(restored.contains(THETA[:2]), sets.contains(THETA[:2]))
    assert points.names == grid.names
    arrays = [
        restored.mask,
        restored.levels,
        restored.pvalues.values,
        restored.grid.points,
        restored.grid.spacing,
        points.weights,
        points.bounds,
        points.support,
        copied(calibrator).levels_,
    ]
    assert [array.flags.writeable for array in arrays] == [False] * len(arrays)


def _simulate_draws(theta, rng):
    # any columns after the first two are nuisance parameters without effect
    return theta[:, None, :2] + rng.normal(size=(len(theta), 5, 2))


@pytest.mark.parametrize("columns", [["b", "a"], ["b", "a", "nu"]])
def test_coverage_exact_refuses_points_whose_names_are_not_those_of_the_calibration(columns):
    calibrator = _fit(DataFrame(THETA, columns=["a", "b"]))
    points = np.zeros((3, len(columns)))
    for exchanged in (DataFrame(points, columns=columns), fab.Grid(points, names=columns)):
        with pytest.raises(ValueError, match=r"theta has the names \['b', 'a'"):
            fab.coverage_exact(calibrator, _simulate_draws, exchanged, n_rep=2, theta_dim=2)
    # labels for a plot are for a Grid alone, as in `confidence_sets`
    labels = ["$a$", "$b$", "$c$"][: len(columns)]
    report = fab.coverage_exact(
        calibrator, _simulate_draws, fab.Grid(points, names=labels), n_rep=2, theta_dim=2
    )
    assert report.names == tuple(labels)
    with pytest.raises(ValueError, match=r"the calibration has \['a', 'b'\]"):
        fab.coverage_exact(
            calibrator, _simulate_draws, DataFrame(points, columns=labels), n_rep=2, theta_dim=2
        )


def test_coverage_exact_compares_the_names_of_the_nuisance_parameters_too():
    theta = np.hstack([THETA, THETA])
    calibrator = fab.Calibrator(
        STATISTIC, method="marginal_conformal", levels=0.9, nuisance="average"
    ).fit(DataFrame(theta, columns=["a", "b", "nu", "eta"]), X, theta_dim=2)
    exchanged = ["a", "b", "eta", "nu"]
    for points in (DataFrame(theta[:3], columns=exchanged), fab.Grid(theta[:3], names=exchanged)):
        with pytest.raises(ValueError, match=r"theta has the names \['a', 'b', 'eta', 'nu'\]"):
            fab.coverage_exact(calibrator, _simulate_draws, points, n_rep=2)
    # without names, or with those of a data frame, the report has the calibration's
    for points in (theta[:3], DataFrame(theta[:3], columns=["a", "b", "nu", "eta"])):
        report = fab.coverage_exact(calibrator, _simulate_draws, points, n_rep=2)
        assert report.names == ("a", "b", "nu", "eta")


def test_coverage_exact_names_the_parameters_of_interest_as_the_calibration_does():
    calibrator = _fit(DataFrame(THETA, columns=["a", "b"]))
    report = fab.coverage_exact(calibrator, _simulate_draws, np.zeros((1, 4)), n_rep=2, theta_dim=2)
    assert report.names == ("a", "b", "ν1", "ν2")
    # repeated names tell nothing apart, and a report has none of them
    calibrator = _fit(DataFrame(THETA, columns=["a", "a"]))
    assert fab.coverage_exact(calibrator, _simulate_draws, THETA[:1], n_rep=2).names is None


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a coarse grid
@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")  # its corners
@pytest.mark.parametrize("exact", [fab.coverage_exact, fab.power_exact])
def test_exact_diagnostics_compare_the_names_of_the_points_with_those_of_the_sets(exact):
    grid = fab.Grid.regular([[-4, 4], [-4, 4]], 3, names=["a", "b"])

    calibrator = _fit()

    def method(x):
        return calibrator.confidence_sets(grid, x)

    for columns in (["b", "a"], ["nu", "a", "b"]):
        points = np.zeros((1, len(columns)))
        for exchanged in (fab.Grid(points, names=columns), DataFrame(points, columns=columns)):
            with pytest.raises(ValueError, match=r"but the sets' grid has \['a', 'b'\]"):
                exact(method, _simulate_draws, exchanged, n_rep=2, theta_dim=2)
    for points, expected in (
        (fab.Grid([[0, 0]], names=["$a$", "$b$"]), ("$a$", "$b$")),
        # as in `coverage`, the names of a data frame are not used
        (DataFrame([[0, 0]], columns=["mass", "age"]), ("a", "b")),
    ):
        assert exact(method, _simulate_draws, points, n_rep=2).names == expected


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # a coarse grid
@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")  # its corners
def test_reports_of_a_calibrator_name_the_parameters_as_the_calibration_does():
    names, points = ("a", "b"), THETA[:40] + 0.01
    calibrator = _fit(DataFrame(THETA, columns=names))
    labeled = fab.Grid(GRID.points, names=["$a$", "$b$"])

    def coverage(owner, **options):
        return owner.coverage(points, X[:40], n_boot=0, **options).names

    def power(grid, **options):
        return calibrator.power(grid, points, X[:40], n_boot=0, **options).names

    assert coverage(calibrator) == power(GRID) == names
    assert coverage(calibrator, axes=[1]) == power(GRID, axes=[1]) == ("b",)
    assert coverage(calibrator, grid=labeled) == power(labeled) == ("$a$", "$b$")
    # repeated names tell nothing apart
    assert coverage(_fit(DataFrame(THETA, columns=["a", "a"]))) is None
