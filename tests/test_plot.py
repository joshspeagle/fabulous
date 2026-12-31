"""The plots (spec §12, test-plan §12): each draws on the Agg backend and returns its axis."""

import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.lines import Line2D
from sklearn.dummy import DummyRegressor

import fabulous as fab
from fabulous._brand import FILL, THEMES
from fabulous.diagnostics._regions import _clopper_pearson
from fabulous.plot._colors import _sequential
from fabulous.plot._pvalues import _tail

plt.switch_backend("Agg")


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _sets(grid, radii, levels):
    # balls of the given radii around the origin, one per level, for one observation
    distance = np.linalg.norm(grid.points, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)
        return fab.ConfidenceSets((distance <= np.array(radii)[:, None])[None], grid, levels)


REGULAR = {p: fab.Grid.regular([[-3, 3]] * p, n) for p, n in ((1, 61), (2, 21), (3, 9))}
SAMPLED = {p: fab.Grid(np.random.default_rng(p).uniform(-3, 3, size=(200, p))) for p in (1, 2, 3)}
LIGHT = {role: matplotlib.colors.to_rgba(hex) for role, hex in THEMES["light"].items()}


def test_one_dimensional_sets_draw_each_level_as_the_cells_of_its_interval():
    # the widest set holds the whole grid, whose end cells are clipped to its bounds
    sets = _sets(REGULAR[1], [1.0, 2.0, 5.0], [0.68, 0.9, 0.99])
    ax = sets.plot()
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("θ", "level")
    for collection, interval in zip(ax.collections, sets.intervals()[0], strict=True):
        (low, high), *_ = collection.get_paths()[0].get_extents().get_points().T
        np.testing.assert_allclose([low, high], interval[0])


@pytest.mark.parametrize("grids", [REGULAR, SAMPLED], ids=["regular", "sampled"])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_sets_draw_in_any_dimension_on_any_grid(grids, p):
    drawn = fab.plot.sets(_sets(grids[p], [1.0, 2.0], [0.68, 0.95]))
    assert np.shape(drawn) == ((p, p) if p > 2 else ())


@pytest.mark.parametrize("grids", [REGULAR, SAMPLED], ids=["regular", "sampled"])
@pytest.mark.parametrize("p", [1, 2])
def test_pvalues_draw_one_and_two_dimensions_with_the_grids_names(grids, p):
    grid = fab.Grid(grids[p].points, names=["a", "b"][:p])
    values = np.exp(-np.sum(grid.points**2, axis=1))[None]
    ax = fab.PValues(values, grid).plot()
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("a", "p-value" if p == 1 else "b")
    if p == 2:
        assert ax.collections[0].colorbar.ax.get_ylabel() == "p-value"


@pytest.mark.parametrize("grids", [REGULAR, SAMPLED], ids=["regular", "sampled"])
@pytest.mark.parametrize("p", [1, 2])
def test_compare_draws_one_entry_per_method(grids, p):
    methods = {"narrow": _sets(grids[p], [1.0], 0.9), "wide": _sets(grids[p], [2.0], 0.9)}
    ax = fab.plot.compare(methods)
    if p == 1:
        assert [label.get_text() for label in ax.get_yticklabels()] == ["narrow", "wide"]
    else:
        assert _legend(ax) == ["narrow", "wide"]


@pytest.mark.parametrize("p", [1, 2])
def test_compare_names_its_axes_by_the_grids_names(p):
    grid = fab.Grid.regular([[-3, 3]] * p, 21, names=["a", "b"][:p])
    ax = fab.plot.compare({"one": _sets(grid, [1.0], 0.9)})
    assert (ax.get_xlabel(), ax.get_ylabel()) == (("a", "") if p == 1 else ("a", "b"))


def test_a_two_dimensional_coverage_rings_the_theta_whose_band_excludes_the_nominal_level():
    theta = np.random.default_rng(0).uniform(-1, 1, size=(20, 2))
    estimate = np.linspace(0.7, 0.99, 20)
    report = fab.CoverageReport(theta, estimate, estimate - 0.01, estimate + 0.01, 0.9)
    points, ring = report.plot().collections[:2]
    excluded = np.abs(estimate - 0.9) > 0.01
    np.testing.assert_array_equal(ring.get_offsets(), theta[excluded])
    assert set(map(tuple, theta[excluded])) > set(map(tuple, report.undercovered()))
    assert "ringed: band excludes nominal" in points.colorbar.ax.get_ylabel()


@pytest.mark.parametrize(
    ("level", "scale", "ends"),
    [(0.9, (0.8, 1.0), "min"), (0.4, (0.0, 0.8), "max")],
)
def test_the_colors_of_a_coverage_map_are_centered_on_its_level_whatever_the_estimates(
    level, scale, ends
):
    # from 1 − 2α to 1, or from 0 to twice a level below one half
    narrow = fab.CoverageReport([[0, 0], [1, 1]], [level - 0.01, level + 0.01], None, None, level)
    wide = fab.CoverageReport([[0, 0], [1, 1]], [0.3, 1.0], None, None, level)
    for report, extend in ((narrow, "neither"), (wide, ends)):
        ax = report.plot()
        points = ax.collections[0]
        np.testing.assert_allclose(points.get_clim(), scale)
        assert points.colorbar.extend == extend
        assert points.colorbar.ax.get_yticklabels()[2].get_text() == f"{level:g}, nominal"
    # the alert color at the low end, the frequentist one at the high end, and at the level
    # the nominal color at an opacity of 0.6 over the background
    neutral = 0.6 * np.array(LIGHT["nominal"]) + 0.4
    for value, color in ((0.0, LIGHT["alert"]), (0.5, neutral), (1.0, LIGHT["frequentist"])):
        np.testing.assert_allclose(points.cmap(value), color, atol=2 / 255)


@pytest.mark.parametrize("miss", [1e-3, 5.7e-7])
def test_the_color_bar_of_a_level_near_one_has_distinct_labels_near_its_ticks(miss):
    level = 1 - miss
    ax = fab.CoverageReport([[0, 0], [1, 1]], [level, 1.0], None, None, level).plot()
    key = ax.collections[0].colorbar
    labels = [label.get_text().removesuffix(", nominal") for label in key.ax.get_yticklabels()]
    assert len(set(labels)) == 5
    np.testing.assert_allclose(np.array(labels, float), key.get_ticks(), rtol=0, atol=miss / 100)


def test_the_key_of_a_coverage_map_in_a_new_figure_is_not_cut():
    values = [0.9, 0.7], [0.8, 0.6], [1.0, 0.8]
    ax = fab.CoverageReport([[0, 0], [1, 1]], *values, 0.9).plot()
    ax.figure.canvas.draw()
    key = ax.collections[0].colorbar.ax.yaxis.label.get_window_extent()
    assert key.x1 <= ax.figure.bbox.x1
    # as a caller does to add its own layout
    plt.tight_layout()


def _exact(estimates, level=0.9, n_rep=50):
    # a report of coverage_exact at θ = 0, 1, …, whose sets cover in the given shares
    shares = np.repeat(estimates, n_rep) > np.tile(np.arange(n_rep) / n_rep, len(estimates))
    theta = np.arange(len(estimates), dtype=float)[:, None]
    return fab.coverage_exact(
        lambda x: lambda theta: shares, lambda theta, rng: theta, theta, n_rep=n_rep, level=level
    )


def test_exact_coverage_is_drawn_as_separate_points_with_their_intervals():
    report = _exact([0.92, 0.6, 0.9])
    ax = report.plot()
    (points, _, (bars,)) = ax.containers[0]
    assert points.get_linestyle() == "None"
    np.testing.assert_allclose(points.get_ydata(), report.estimate)
    drawn = np.array([bar[:, 1] for bar in bars.get_segments()])
    np.testing.assert_allclose(drawn, np.column_stack([report.lower, report.upper]))
    # the bars and the mark of the one below nominal, without a band
    assert len(ax.collections) == 2
    np.testing.assert_allclose(ax.collections[-1].get_offsets(), [[1, 0.6]])


@pytest.mark.parametrize("scale", [1e-9, 1e6])
def test_exact_reports_at_the_same_theta_are_drawn_beside_each_other(scale):
    reports = [_exact([0.92, share, 0.9]) for share in (0.6, 0.5, 0.4)]
    for report in reports:
        report.theta = report.theta * scale
    ax = None
    for name, report in zip("abc", reports, strict=True):
        ax = report.plot(ax=ax, label=name)
    ax.figure.canvas.draw()
    drawn = [each.lines[0] for each in ax.containers]
    for line, report in zip(drawn, reports, strict=True):
        np.testing.assert_array_equal(line.get_xdata(), report.theta[:, 0])
    pixels = [line.get_transform().transform(line.get_xydata()) for line in drawn]
    aside = [(each - pixels[0])[:, 0] * 72 / ax.figure.dpi for each in pixels]
    np.testing.assert_allclose(aside, [[0] * 3, [5] * 3, [-5] * 3], atol=1e-6)
    # the marks of under-coverage are on the points, and the axis holds every interval
    marks = [each for each in ax.collections if isinstance(each, PathCollection)]
    for mark, each in zip(marks, pixels, strict=True):
        at = mark.get_offset_transform().transform(mark.get_offsets())
        np.testing.assert_allclose(at, each[1:2])
    assert ax.get_ylim()[0] < min(report.lower.min() for report in reports)
    assert ax.get_xlim()[0] < 0 and 2 * scale < ax.get_xlim()[1] < 2.2 * scale


def test_the_exact_intervals_of_the_cells_are_drawn_with_an_estimated_coverage():
    rng = np.random.default_rng(0)
    theta = rng.uniform(-1, 1, size=(800, 1))
    covered = rng.uniform(size=800) < np.where(theta[:, 0] > 0, 0.9, 0.5)
    # the grid starts within the second cell, near −0.5 to 0
    grid = np.linspace(-0.4, 1, 8)
    report = fab.coverage(covered, theta, level=0.9, grid=grid, bins=4, n_boot=0, rng=1)
    ax = report.plot()
    points, _, (across, bars) = ax.containers[0]
    edges = np.array([-0.4, *report.bins.edges[0][1:], 1.0])
    drawn = np.array([bar[:, 0] for bar in across.get_segments()])
    np.testing.assert_allclose(drawn, np.column_stack([edges[:-1], edges[1:]]))
    np.testing.assert_allclose(points.get_ydata(), report.bins.estimate[1:])
    drawn = np.array([bar[:, 1] for bar in bars.get_segments()])
    interval = np.column_stack([report.bins.lower, report.bins.upper])
    np.testing.assert_allclose(drawn, interval[1:])
    assert "cell average, 95% interval" in _legend(ax)
    # a report at one θ has no width over which to draw a cell
    report = fab.coverage(covered, theta, level=0.9, grid=[[0.5]], n_boot=0, rng=1)
    assert _legend(report.plot()) == ["estimate", "nominal"]


def _legend(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def _volumes(scale):
    return fab.PowerReport([[0.0], [1.0]], [scale, 2 * scale], None, None, 0.9)


@pytest.mark.parametrize(
    ("first", "second", "shared"),
    [
        (_exact([0.6, 0.92]), _exact([0.92, 0.6]), ["nominal", "below nominal"]),
        (
            fab.CoverageReport([[0], [1]], [0.5, 0.9], [0.4, 0.8], [0.6, 1.0], 0.9),
            fab.CoverageReport([[0], [1]], [0.9, 0.5], [0.8, 0.4], [1.0, 0.6], 0.9),
            ["nominal", "below nominal"],
        ),
        (_volumes(1.0), _volumes(2.0), []),
        (
            fab.ExpectedCoverageReport([0.5, 0.9], [0.5, 0.8], [0.4, 0.7], [0.6, 0.85], 50),
            fab.ExpectedCoverageReport([0.5, 0.9], [0.4, 0.9], [0.3, 0.8], [0.45, 0.95], 50),
            ["nominal", "below nominal"],
        ),
    ],
    ids=["coverage_exact", "coverage", "power", "expected_coverage"],
)
def test_reports_on_one_axis_have_their_own_names_and_colors_in_one_legend(first, second, shared):
    ax = first.plot(label="one")
    second.plot(ax=ax, label="two")
    assert sorted(_legend(ax)) == sorted([*shared, "one", "two"])
    colors = _handle_colors(ax)
    assert (colors["one"], colors["two"]) == (LIGHT["frequentist"], LIGHT["bayes"])
    # a role of the identity by its name, and a color of matplotlib
    ax = first.plot(label="one", color="other")
    second.plot(ax=ax, label="two", color="black")
    colors = _handle_colors(ax)
    assert (colors["one"], colors["two"]) == (LIGHT["other"], (0, 0, 0, 1))


def _handle_colors(ax):
    handles, labels = ax.get_legend_handles_labels()
    lines = [getattr(handle, "lines", [handle])[0] for handle in handles]
    return {
        label: matplotlib.colors.to_rgba(line.get_color())
        for label, line in zip(labels, lines, strict=True)
        if isinstance(line, Line2D)
    }


def test_p_values_of_several_observations_share_an_axis_with_a_legend():
    grid = REGULAR[1]
    pvalues = fab.PValues(np.exp(-((grid.points.T - [[0.0], [1.0]]) ** 2)), grid)
    ax = pvalues.plot(0, label="x = 0")
    pvalues.plot(1, ax=ax, label="x = 1", color="other")
    assert _legend(ax) == ["x = 0", "x = 1"]
    assert ax.lines[1].get_color() == LIGHT["other"]


@pytest.mark.parametrize("option", [{"label": "one"}, {"color": "black"}])
def test_two_dimensional_maps_refuse_a_label_and_a_color(option):
    values = [0.9, 0.7], None, None, 0.9
    maps = [
        fab.CoverageReport([[0, 0], [1, 1]], *values),
        fab.PowerReport([[0, 0], [1, 1]], *values),
        fab.PValues(np.ones((1, len(REGULAR[2]))), REGULAR[2]),
    ]
    for each in maps:
        with pytest.raises(ValueError, match="label and color apply in one dimension"):
            each.plot(**option)


@pytest.mark.parametrize("grids", [REGULAR, SAMPLED], ids=["regular", "sampled"])
def test_given_parameter_values_are_marked_in_every_panel_even_outside_the_grid(grids):
    ax = _sets(grids[1], [1.0], 0.9).plot(points=[[4.0]])
    assert ax.lines[0].get_xdata()[0] == 4.0 < ax.get_xlim()[1]
    ax = fab.plot.compare({"a": _sets(grids[2], [1.0], 0.9)}, points=[[0.5, 4.0]])
    np.testing.assert_array_equal(ax.lines[-1].get_xydata(), [[0.5, 4.0]])
    assert ax.get_ylim()[1] > 4.0
    value = np.array([0.5, -0.5, 1.5])
    axes = _sets(grids[3], [2.0], 0.9).plot(points=value[None])
    for (i, j), ax in np.ndenumerate(axes):
        if i == j:
            assert ax.lines[0].get_xdata()[0] == value[i]
        elif i > j:
            np.testing.assert_array_equal(ax.lines[0].get_xydata(), [value[[j, i]]])


@pytest.mark.parametrize("grids", [REGULAR, SAMPLED], ids=["regular", "sampled"])
def test_empty_sets_are_marked_on_axes_that_show_the_whole_grid(grids):
    ax = _sets(grids[1], [-1.0, 2.0], [0.68, 0.9]).plot()
    (text,) = ax.texts
    assert (text.get_text(), text.get_position()[1]) == ("empty", 0)
    low, high = grids[1].bounds[0]
    assert ax.get_xlim()[0] <= low < high <= ax.get_xlim()[1]
    assert ax.get_ylim()[0] <= -0.4 < 1.4 <= ax.get_ylim()[1]
    ax = _sets(grids[2], [-1.0, 2.0], [0.68, 0.9]).plot()
    labels = ax.collections[0].colorbar.ax.get_yticklabels()
    assert [label.get_text() for label in labels] == ["0.9", "0.68 (empty)"]
    assert not ax.texts
    ax = _sets(grids[2], [-1.0], 0.9).plot()
    assert [text.get_text() for text in ax.texts] == ["empty"]
    assert ax.get_xlim()[0] <= grids[2].bounds[0, 0]
    methods = {"none": _sets(grids[2], [-1.0], 0.9), "some": _sets(grids[2], [1.0], 0.9)}
    ax = fab.plot.compare(methods)
    assert _legend(ax) == ["none (empty)", "some"]
    assert ax.get_xlim()[0] <= grids[2].bounds[0, 0]


def test_the_panels_of_a_corner_share_the_axis_of_each_parameter():
    grid = fab.Grid.regular([[-3, 3], [0, 10], [5, 6]], 9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)
        sets = fab.ConfidenceSets((np.arange(len(grid)) == 300)[None, None], grid, 0.9)
    axes = sets.plot()
    given = sets.plot(ax=plt.subplots(3, 3)[1])
    for i, j in ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (2, 2)):
        for each in (axes, given):
            np.testing.assert_allclose(each[i, j].get_xlim(), grid.bounds[j])
            if i > j:
                np.testing.assert_allclose(each[i, j].get_ylim(), grid.bounds[i])
    # a change of one panel's limits moves those in its column, and its row beside the diagonal
    axes[2, 0].set(xlim=(0, 1), ylim=(5, 5.5))
    assert axes[0, 0].get_xlim() == axes[1, 0].get_xlim() == (0, 1)
    assert axes[2, 1].get_ylim() == (5, 5.5)
    assert axes[2, 2].get_ylim() == axes[0, 0].get_ylim() != (5, 5.5)


def test_long_names_take_several_lines_and_are_not_cut():
    name = "the name of a method, of many words, that is longer than the margin"
    ax = fab.plot.compare({name: _sets(REGULAR[1], [1.0], 0.9)})
    ax.figure.canvas.draw()
    (label,) = ax.get_yticklabels()
    assert label.get_text().replace("\n", " ") == name
    assert label.get_window_extent().x0 >= 0
    # mathtext cannot span lines
    math = "$\\log_{10} M / M_\\odot + \\mathrm{a\\ long\\ formula}$"
    grid = fab.Grid.regular([-3, 3], 21, names=[f"the stellar mass {math} at birth"])
    ax = _sets(grid, [1.0], 0.9).plot()
    assert ax.get_xlabel() == f"the stellar mass\n{math}\nat birth"
    ax.figure.canvas.draw()
    # the lines of the name itself stay
    ax = fab.plot.compare({"calibrated\nn = 100": _sets(REGULAR[1], [1.0], 0.9)})
    assert ax.get_yticklabels()[0].get_text() == "calibrated\nn = 100"


def test_compare_takes_colors_by_name_and_gives_the_other_methods_those_left():
    methods = {name: _sets(REGULAR[1], [1.0], 0.9) for name in ("HPD", "calibrated", "third")}
    ax = fab.plot.compare(methods, color={"HPD": "bayes"})
    faces = [tuple(each.get_facecolor()[0]) for each in ax.collections]
    roles = ("bayes", "frequentist", "other")
    assert faces == [LIGHT[role] for role in roles]


def _step_calibrator():
    # t is uniform on [0, 1], apart from θ in [0.5, 0.53], where it is far above the cutoff
    # of a learner that is constant in θ
    rng = np.random.default_rng(0)
    theta, t = rng.random((4000, 1)), rng.random(4000)
    t[(theta[:, 0] > 0.5) & (theta[:, 0] < 0.53)] = 5.0
    constant = DummyRegressor(strategy="quantile", quantile=0.5)
    statistic = fab.Statistic(lambda theta, x: x[:, 0])
    calibrator = fab.Calibrator(statistic, levels=[0.68, 0.9], estimator=constant, random_state=1)
    with pytest.warns(fab.CalibrationWarning, match="too low at some θ"):
        return calibrator.fit(theta, t[:, None])


def test_critical_values_are_drawn_over_the_held_out_statistics_with_the_flagged_range():
    calibrator = _step_calibrator()
    theta = np.linspace(0.01, 0.99, 50)[:, None]
    x = np.linspace(0, 1, 50)[:, None]
    ax = fab.plot.critical_values(calibrator, theta, x)
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), np.hstack([theta, x]))
    for line, level in zip(ax.lines, (0.68, 0.9), strict=True):
        along = line.get_xdata()
        assert (along[0], along[-1]) == (0.01, 0.99)
        expected = calibrator.critical_values(along[:, None], level)
        np.testing.assert_array_equal(line.get_ydata(), expected)
    assert [text.get_text() for text in ax.texts] == ["0.68", "0.9"]
    # one range, which reaches at most a neighborhood of 100 pairs, 0.025, beyond the misses
    (flagged,) = ax.patches
    # matplotlib 3.8 draws the range as a Polygon, later versions as a Rectangle
    along = flagged.get_window_extent().transformed(ax.transData.inverted())
    low, high = along.x0, along.x1
    assert 0.44 < low < 0.5 < 0.53 < high < 0.59
    assert set(_legend(ax)) == {"flagged by fit", "held-out statistic", "critical value"}
    ax = fab.plot.critical_values(calibrator, theta, x, level=0.9)
    assert [text.get_text() for text in ax.texts] == ["0.9"]


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")  # few pairs, by design
def test_infinite_critical_values_and_statistics_are_marked_at_the_top_of_the_axis():
    # five pairs cannot give a finite cutoff at 0.9, and give one at 0.5
    statistic = fab.Statistic(lambda theta, x: x[:, 0])
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=[0.5, 0.9])
    calibrator.fit(np.arange(5.0)[:, None], np.arange(5.0)[:, None])
    theta = np.arange(0.5, 4)[:, None]
    ax = fab.plot.critical_values(calibrator, theta, [[1.0], [np.inf], [2.0], [3.0]])
    finite, infinite, marks = ax.lines
    assert np.isfinite(finite.get_ydata()).all() and np.isnan(infinite.get_ydata()).all()
    np.testing.assert_array_equal(marks.get_xdata(), infinite.get_xdata())
    assert marks.get_transform() == ax.get_xaxis_transform()
    assert "infinite critical value" in _legend(ax)
    below, above = ax.collections
    assert (len(below.get_offsets()), above.get_offsets()[:, 0].tolist()) == (3, [1.5])
    assert ax.texts[1].xy[1] == ax.get_ylim()[1]
    # nothing finite at all still gives an axis
    fab.plot.critical_values(calibrator, theta, np.full((4, 1), np.inf), level=0.9)


def test_critical_values_and_statistics_near_the_largest_float_are_drawn_as_infinite_ones():
    # a calibrator gives the largest float64, in place of infinity, beyond its pairs
    calibrator = _step_calibrator()
    cutoffs, largest = calibrator.critical_values, np.finfo(np.float64).max

    def critical_values(theta, level=None):
        ends = [theta[:, 0] < 0.1, theta[:, 0] > 0.9]
        values = cutoffs(theta, level)
        return np.where(np.any(ends, axis=0)[:, None], [[np.inf, largest]], values)

    calibrator.critical_values = critical_values
    theta = np.linspace(0, 1, 50)[:, None]
    x = np.where(theta > 0.8, largest, theta)
    ax = fab.plot.critical_values(calibrator, theta, x)
    *curves, marks = ax.lines
    along = curves[0].get_xdata()
    beyond = (along < 0.1) | (along > 0.9)
    for curve in curves:
        np.testing.assert_array_equal(np.isnan(curve.get_ydata()), beyond)
    np.testing.assert_array_equal(marks.get_xdata(), along[beyond])
    np.testing.assert_array_equal(ax.collections[1].get_offsets()[:, 0], theta[theta > 0.8])
    assert ax.get_ylim()[1] < 2
    ax.figure.canvas.draw()


def test_the_legend_of_critical_values_covers_no_mark_at_the_top_of_the_axis():
    calibrator = _step_calibrator()
    theta = np.linspace(0, 1, 2001)[:, None]
    # a cloud over the lower part of the axis, whose top holds few points besides the marks
    x = np.random.default_rng(0).uniform(0, 2.2, size=(2001, 1))
    x[::100], x[::250] = 3, 9
    ax = fab.plot.critical_values(calibrator, theta, x)
    ax.figure.canvas.draw()
    marks = ax.collections[1]
    top = marks.get_offset_transform().transform(marks.get_offsets())[:, 1].min()
    assert ax.get_legend().get_window_extent().y1 < top - 4


@pytest.mark.filterwarnings("ignore::fabulous.CalibrationWarning")  # few pairs, by design
def test_critical_values_warn_about_reused_pairs_and_refuse_two_parameters():
    statistic = fab.Statistic(lambda theta, x: x[:, 0])
    calibrator = fab.Calibrator(statistic, method="marginal_conformal", levels=0.5)
    theta, x = np.arange(20.0)[:, None], np.arange(20.0)[:, None]
    calibrator.fit(theta, x)
    with pytest.warns(fab.DataReuseWarning, match="20 of 20"):
        fab.plot.critical_values(calibrator, theta, x)
    two = np.random.default_rng(0).random((20, 2))
    calibrator.fit(two, x)
    with pytest.raises(ValueError, match="one parameter of interest to be drawn, got 2"):
        fab.plot.critical_values(calibrator, two, x)


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_coverage_draws_each_role_in_the_theme_of_the_axes_background_whatever_the_style(theme):
    # matplotlib's default style, whose cycle is not the identity's, on axes of each
    # theme's background
    colors = {role: matplotlib.colors.to_rgba(hex) for role, hex in THEMES[theme].items()}
    theta = np.linspace(-1, 1, 20)
    estimate = np.linspace(0.7, 0.95, 20)
    with matplotlib.rc_context(matplotlib.rcParamsDefault):
        axes = plt.subplots(1, 2)[1]
    for ax in axes:
        ax.set_facecolor(THEMES[theme]["background"])
    one = fab.CoverageReport(theta[:, None], estimate, estimate - 0.05, estimate + 0.05, 0.9)
    one.plot(ax=axes[0])
    two = fab.CoverageReport(np.c_[theta, theta], estimate, estimate, estimate, 0.9)
    points = two.plot(ax=axes[1]).collections[0]
    band, below = axes[0].collections
    estimated, nominal = (matplotlib.colors.to_rgba(line.get_color()) for line in axes[0].lines)
    assert tuple(band.get_edgecolor()[0]) == colors["frequentist"]
    assert estimated == colors["frequentist"]
    assert nominal == colors["nominal"]
    # the estimates whose upper band is below 0.9 are marked in the alert color
    marked = one.estimate[one.upper < 0.9]
    np.testing.assert_array_equal(below.get_offsets(), np.c_[one.undercovered(), marked])
    assert tuple(below.get_facecolor()[0]) == colors["alert"]
    # a coverage below 1 − 2α takes the alert color
    assert tuple(points.cmap(points.norm(0.7))) == colors["alert"]


def test_expected_coverage_draws_the_levels_below_their_interval_in_the_alert_color():
    report = fab.ExpectedCoverageReport([0.5, 0.9], [0.5, 0.85], [0.45, 0.82], [0.55, 0.88], 500)
    ax = report.plot()
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("nominal level", "expected coverage")
    points = ax.containers[0].lines[0]
    assert points.get_color() == LIGHT["frequentist"]
    np.testing.assert_array_equal(points.get_xdata(), report.levels)
    below = ax.collections[-1]
    assert tuple(below.get_facecolor()[0]) == LIGHT["alert"]
    np.testing.assert_array_equal(below.get_offsets()[:, 0], report.undercovered())


@pytest.mark.parametrize(
    ("report", "drawn"),
    [
        (
            fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.85, 0.6], [0.95, 0.8], 0.9),
            {"band", "estimate", "nominal", "below nominal"},
        ),
        (
            fab.ExpectedCoverageReport([0.5, 0.9], [0.5, 0.8], [0.4, 0.7], [0.6, 0.85], 50),
            {"estimate, 95% interval", "nominal", "below nominal"},
        ),
    ],
    ids=["coverage", "expected_coverage"],
)
def test_the_legend_of_a_coverage_names_the_nominal_level_and_the_estimates_below_it(report, drawn):
    assert set(_legend(report.plot())) == drawn


@pytest.mark.parametrize(
    ("kind", "quantity"), [(fab.CoverageReport, "coverage"), (fab.PowerReport, "expected volume")]
)
def test_a_report_names_its_quantity_on_the_axis_or_the_colorbar(kind, quantity):
    values = [0.9, 0.7], [0.85, 0.6], [0.95, 0.8]
    assert kind([[0.0], [1.0]], *values, 0.9).plot().get_ylabel() == quantity
    points = kind([[0.0, 2.0], [1.0, 3.0]], *values, 0.9).plot().collections[0]
    assert points.colorbar.ax.get_ylabel().split("\n")[0] == quantity


def test_maps_on_given_axes_start_from_those_axes_background():
    with matplotlib.rc_context(fab.plot.style("dark")):
        ax = plt.subplots()[1]
    grid = REGULAR[2]
    fab.plot.pvalues(fab.PValues(np.zeros((1, len(grid))), grid), ax=ax)
    # the lowest value is a region's tint of the frequentist color over the dark background
    dark = {role: np.asarray(matplotlib.colors.to_rgb(hex)) for role, hex in THEMES["dark"].items()}
    tint = FILL * dark["frequentist"] + (1 - FILL) * dark["background"]
    np.testing.assert_allclose(ax.collections[0].cmap(0.0)[:3], tint, atol=1 / 255)


def test_one_dimensional_nested_sets_take_the_shade_of_cells_as_deep_and_an_outline():
    # levels out of order and one repeated: a level's shade is that of a 2-D cell held by
    # the sets of the levels at or above it, on the axes' own map
    levels = [0.9, 0.68, 0.99, 0.9]
    ax = _sets(REGULAR[1], [2.0, 1.0, 5.0, 2.0], levels).plot()
    shades = _sequential(ax)(np.array([3, 4, 1, 3]) / 4)
    for bars, shade in zip(ax.collections, shades, strict=True):
        np.testing.assert_allclose(bars.get_facecolor()[0], shade)
        assert tuple(bars.get_edgecolor()[0]) == LIGHT["frequentist"]


@pytest.mark.parametrize(
    ("figure", "subfigure", "theme"),
    [("white", False, "light"), ("black", False, "dark"), ("black", True, "dark")],
)
def test_transparent_axes_take_the_theme_and_tint_of_the_figure_behind_them(
    figure, subfigure, theme
):
    fig = plt.figure(facecolor=figure)
    ax = (fig.subfigures(1, 2)[0] if subfigure else fig).subplots()
    ax.set_facecolor("none")
    fab.plot.pvalues(fab.PValues(np.zeros((1, len(REGULAR[2]))), REGULAR[2]), ax=ax)
    behind = np.asarray(matplotlib.colors.to_rgb(figure))
    color = np.asarray(matplotlib.colors.to_rgb(THEMES[theme]["frequentist"]))
    tint = FILL * color + (1 - FILL) * behind
    np.testing.assert_allclose(ax.collections[0].cmap(0.0)[:3], tint, atol=1 / 255)


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # sets at the boundary, by design
def test_compare_on_a_regular_grid_fills_every_cell_of_each_set_even_the_whole_grid():
    grid = REGULAR[2]
    edge = (grid.points[:, 0] >= 2)[None, None]
    methods = {"all": _sets(grid, [10.0], 0.9), "edge": fab.ConfidenceSets(edge, grid, 0.9)}
    ax = fab.plot.compare(methods)
    meshes = [each for each in ax.collections if isinstance(each, QuadMesh)]
    filled = sorted(int(mesh.get_array().count()) for mesh in meshes)
    assert filled == sorted(int(each.mask.sum()) for each in methods.values())


def test_compare_outlines_each_region_on_a_regular_grid_in_its_color():
    methods = {"narrow": _sets(REGULAR[2], [1.0], 0.9), "wide": _sets(REGULAR[2], [2.0], 0.9)}
    with matplotlib.rc_context(fab.plot.style()):
        ax = fab.plot.compare(methods)
    # the legend has a ground, since the sets can fill the axis
    assert ax.get_legend().get_frame_on()
    outlines = [each for each in ax.collections if not isinstance(each, QuadMesh)]
    edges = {tuple(each.get_edgecolor()[0]) for each in outlines}
    light = THEMES["light"]
    assert edges == {matplotlib.colors.to_rgba(light[role]) for role in ("frequentist", "bayes")}


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_compare_draws_only_the_identity_colors_other_than_the_alert(theme):
    # matplotlib's default cycle holds an orange near the alert; five named rows repeat
    # the identity's three colors instead
    with matplotlib.rc_context(fab.plot.style(theme) if theme == "dark" else {}):
        methods = {str(j): _sets(REGULAR[1], [1.0 + j], 0.9) for j in range(5)}
        ax = fab.plot.compare(methods)
    faces = [tuple(each.get_facecolor()[0]) for each in ax.collections]
    roles = [matplotlib.colors.to_rgba(THEMES[theme][r]) for r in ("frequentist", "bayes", "other")]
    assert faces == roles + roles[:2]


def test_compare_on_a_sampled_grid_draws_the_smaller_set_over_the_larger():
    grid = SAMPLED[2]
    ax = fab.plot.compare({"narrow": _sets(grid, [1.0], 0.9), "wide": _sets(grid, [2.0], 0.9)})
    narrow = _sets(grid, [1.0], 0.9).mask.sum()
    assert len(ax.collections[-1].get_offsets()) == narrow


def test_projected_points_of_a_sampled_grid_draw_the_deepest_last():
    axes = fab.plot.sets(_sets(SAMPLED[3], [1.5, 2.5], [0.68, 0.95]))
    depth = axes[1, 0].collections[0].get_array()
    assert (np.diff(depth) >= 0).all()


def test_two_dimensional_sets_key_one_labeled_color_per_level_at_its_center():
    ax = _sets(REGULAR[2], [1.0, 2.0, 2.5], [0.68, 0.95, 0.99]).plot()
    key = ax.collections[0].colorbar
    edges = key.norm.boundaries
    assert key.cmap.N == len(edges) - 1 == 3
    # each depth keeps the shade of the 1-D rows of the levels at or above it
    np.testing.assert_allclose(key.cmap.colors, _sequential(ax)(np.arange(1, 4) / 3))
    np.testing.assert_allclose(key.get_ticks(), (edges[:-1] + edges[1:]) / 2)
    assert [label.get_text() for label in key.ax.get_yticklabels()] == ["0.99", "0.95", "0.68"]
    assert key.ax.get_ylabel() == "level"


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # many small sets, by design
def test_sets_of_many_levels_shade_by_their_full_count():
    grid = REGULAR[2]
    levels = np.linspace(0.01, 0.99, 300)
    sets = fab.PValues(np.exp(-np.sum(grid.points**2, axis=1))[None], grid).sets(levels)
    ax = sets.plot()
    assert ax.collections[0].get_array().max() == sets.mask[0].sum(axis=0).max() > 255


def test_corner_plots_accept_a_nested_list_of_axes():
    axes = plt.subplots(3, 3)[1].tolist()
    fab.plot.sets(_sets(REGULAR[3], [1.0], 0.9), ax=axes)


def _report(kind, axes, level=0.9):
    # a report over the given axes at three points, with its coordinates distinct per column
    theta = np.arange(3.0)[:, None] + 10 * np.arange(len(axes))
    report = fab.CoverageReport if kind == "coverage" else fab.PowerReport
    return report(theta, [0.95, 0.8, 0.9], [0.9, 0.7, 0.85], [1.0, 0.85, 0.95], level, axes=axes)


def test_pairs_put_each_report_in_the_panel_of_its_axes_and_hide_the_rest():
    coverage = [_report("coverage", [2, 0]), _report("coverage", [1])]
    power = [_report("power", [0, 2])]
    axes = fab.plot.pairs(report for report in coverage + power)
    # below the diagonal at (θ3, θ1), drawn with θ1 across: the report's second column
    lower = axes[2, 0].collections[0].get_offsets()
    np.testing.assert_array_equal(lower, coverage[0].theta[:, [1, 0]])
    # above the diagonal at (θ1, θ3), with θ3 across: the report's second column
    upper = axes[0, 2].collections[0].get_offsets()
    np.testing.assert_array_equal(upper, power[0].theta[:, [1, 0]])
    assert axes[1, 1].lines[0].get_ydata().tolist() == [0.95, 0.8, 0.9]
    drawn = {(i, j) for (i, j), ax in np.ndenumerate(axes) if ax.axison}
    assert drawn == {(2, 0), (0, 2), (1, 1)}
    labels = {(i, j): (axes[i, j].get_xlabel(), axes[i, j].get_ylabel()) for i, j in drawn}
    assert labels == {
        (2, 0): ("θ1", "θ3"),
        (0, 2): ("θ3", "θ1"),
        (1, 1): ("θ2", "coverage"),
    }
    keys = [axes[i, j].collections[0].colorbar.ax.get_ylabel() for i, j in [(2, 0), (0, 2)]]
    assert keys == ["coverage\n(ringed: band excludes nominal)", "expected volume"]


def test_pairs_ring_the_theta_whose_band_excludes_the_level_in_the_panels_order_of_the_axes():
    # a report over (θ3, θ1), drawn with θ1 across: its columns are reversed
    report = _report("coverage", [2, 0])
    ring = fab.plot.pairs([report])[2, 0].collections[1]
    np.testing.assert_array_equal(ring.get_offsets(), report.undercovered()[:, [1, 0]])


def test_pairs_name_an_axis_as_any_report_does_and_draw_reports_without_bands():
    # θ1 has a name in the volume's report alone; no band leaves the curve and the nominal
    # level on the diagonal, and no ring in the map
    theta, estimate = np.arange(3.0)[:, None], [0.95, 0.8, 0.9]
    wide = np.hstack([theta, theta])
    line = fab.CoverageReport(theta, estimate, None, None, 0.9)
    square = fab.CoverageReport(wide, estimate, None, None, 0.9)
    volume = fab.PowerReport(wide, estimate, None, None, 0.9, names=["mass", "age"])
    axes = fab.plot.pairs([line, square, volume])
    assert (axes[0, 0].get_xlabel(), axes[0, 0].get_ylabel()) == ("mass", "coverage")
    assert (axes[1, 0].get_xlabel(), axes[1, 0].get_ylabel()) == ("mass", "age")
    assert (len(axes[0, 0].lines), len(axes[0, 0].collections)) == (2, 0)
    points, ring = axes[1, 0].collections
    assert (len(ring.get_offsets()), points.colorbar.ax.get_ylabel()) == (0, "coverage")


@pytest.mark.parametrize("p", [1, 2])
def test_pairs_draw_the_volume_over_each_parameter_in_a_row_below_the_corner(p):
    volumes = [_report("power", [j]) for j in range(p)]
    reports = [*(_report("coverage", [j]) for j in range(p)), *volumes]
    axes = fab.plot.pairs(reports)
    assert axes.shape == (p + 1, p)
    for j, volume in enumerate(volumes):
        below = axes[p, j]
        np.testing.assert_array_equal(below.lines[0].get_ydata(), volume.estimate)
        assert below.lines[0].get_color() == LIGHT["other"]
        assert (axes[j, j].get_ylabel(), below.get_ylabel()) == ("coverage", "expected volume")
        assert below.get_xlabel() == axes[j, j].get_xlabel()
        assert below.get_shared_x_axes().joined(below, axes[j, j])
    # a panel without a report is hidden, and the others keep their places
    given = plt.subplots(3, 2)[1]
    fab.plot.pairs([_report("coverage", [0, 1]), _report("power", [1])], ax=given)
    assert [bool(ax.axison) for ax in given.ravel()] == [False, False, True, False, False, True]


@pytest.mark.parametrize("grids", [REGULAR, SAMPLED], ids=["regular", "sampled"])
def test_a_subset_draws_the_projections_of_the_full_corner_in_its_own_order(grids):
    points = grids[3].points
    grid = fab.Grid(points, names=["a", "b", "c"]) if grids is SAMPLED else REGULAR[3]
    order = (2, 0) if grids is REGULAR else ("c", "a")
    # a set that no symmetry maps to itself, so that exchanged parameters show
    mask = (points @ [1.0, 2.0, 3.0] > 6)[None, None] & (points[:, 0] > -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)
        sets = fab.ConfidenceSets(mask, grid, 0.9)
    marked = [[0.5, -0.5, 1.5]]
    full = sets.plot(points=marked)
    ax = sets.plot(subset=order, points=marked)
    np.testing.assert_array_equal(ax.lines[0].get_xydata(), [[1.5, 0.5]])
    assert (ax.get_xlabel(), ax.get_ylabel()) == (full[2, 2].get_xlabel(), full[0, 0].get_xlabel())
    if grids is REGULAR:
        shown = [np.ma.getmaskarray(each.collections[0].get_array()) for each in (ax, full[2, 0])]
        assert not (shown[1] == shown[1].T).all()
        np.testing.assert_array_equal(shown[0], shown[1].T)
    else:
        drawn, whole = (each.collections[0].get_offsets() for each in (ax, full[2, 0]))
        np.testing.assert_array_equal(drawn, whole[:, ::-1])
    one = sets.plot(subset=[1])
    extents = [each.collections[0].get_datalim(each.transData) for each in (one, full[1, 1])]
    np.testing.assert_allclose(extents[0].get_points(), extents[1].get_points())
    assert sets.plot(subset=[2, 1, 0]).shape == (3, 3)


def test_the_difference_of_expected_coverage_marks_the_levels_whose_band_is_below_nominal():
    # the levels out of order; at 0.9 the interval of the level alone excludes it, and the band
    # of all levels does not
    levels, hits = np.array([0.9, 0.5, 0.2]), np.array([435, 190, 108])
    report = fab.ExpectedCoverageReport(levels, hits / 500, *_clopper_pearson(hits, 500), 500)
    below = report.band()[1] < levels
    np.testing.assert_array_equal(below, [False, True, False])
    np.testing.assert_array_equal(report.undercovered(), [0.9, 0.5])
    ax = report.plot(difference=True, label="one")
    curve = ax.lines[-1]
    np.testing.assert_allclose(curve.get_xydata().T, [[0.2, 0.5, 0.9], [0.016, -0.12, -0.03]])
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[0.5, -0.12]])
    # the edges of the band about zero cross the estimate where the report's band meets the level
    edges = dict(zip(("lower", "upper"), report.band(), strict=True))
    for line, edge in zip(ax.lines[1:3], edges.values(), strict=True):
        level, difference = line.get_xydata().T
        at = np.interp(hits / 500, difference + level, level)
        np.testing.assert_allclose(at, edge, atol=1e-4)
    # a second method on the axis, with the marks named last
    fab.plot.expected_coverage(report, difference=True, ax=ax, label="two")
    assert _legend(ax) == ["nominal", "95% band, 500 pairs", "one", "two", "below the band"]
    assert _handle_colors(ax)["two"] == LIGHT["bayes"]


def test_p_values_at_the_true_theta_are_the_coverage_of_each_region_at_every_level():
    rng = np.random.default_rng(0)
    theta = rng.uniform(-3, 3, size=900)
    # evenly spaced in each third of θ, and too small in the last
    pvalues = np.empty(900)
    for third, power in zip(np.split(np.argsort(theta), 3), (1, 1, 2), strict=True):
        pvalues[third] = rng.permutation((np.arange(300) + 0.5) / 300) ** power
    ax = fab.plot.pvalues_at(pvalues, theta, name="mass")
    curves = [line for line in ax.lines if str(line.get_label()).startswith("mass from")]
    edges = np.quantile(theta, [0, 1 / 3, 2 / 3, 1])
    for curve, low, high in zip(curves, edges[:-1], edges[1:], strict=True):
        inside = pvalues[(theta >= low) & (theta <= high)]
        level, difference = curve.get_xydata().T
        expected = [np.mean(inside > alpha) for alpha in 1 - level]
        np.testing.assert_allclose(difference + level, expected, atol=1e-12)
    # the marks are of the last region alone
    (marks,) = ax.collections
    drawn = set(map(tuple, curves[-1].get_xydata()))
    assert 50 < len(marks.get_offsets()) and set(map(tuple, marks.get_offsets())) <= drawn


@pytest.mark.parametrize(
    ("theta", "regions"),
    [
        # cut at quantiles, these are two regions in most samples
        (np.repeat([0.0, 1, 2], [101, 100, 99]), ["θ = 0", "θ = 1", "θ = 2"]),
        # and these two
        (
            np.r_[np.zeros(120), np.linspace(0.004, 2, 180)],
            ["θ = 0", "θ from 0.00 to 0.88", "θ from 0.90 to 2.00"],
        ),
        (np.zeros(300), ["θ = 0"]),
        (np.linspace(59000, 59030, 300), ["θ from 59000.0 to 59009.9", None, None]),
        (np.linspace(4e-4, 4.92, 300), ["θ from 0.00 to 1.63", None, None]),
        (np.linspace(-3e14, 3e14, 300), ["θ from −3.00e+14 to −1.01e+14", None, None]),
    ],
    ids=["three values", "a value of 40%", "one value", "far from 0", "near 0", "large"],
)
def test_the_regions_of_p_values_keep_equal_theta_together_and_are_named_by_their_ends(
    theta, regions
):
    ax = fab.plot.pvalues_at(np.linspace(0, 1, 300), theta)
    named = [text.split(",")[0] for text in _legend(ax) if text.startswith("θ")]
    assert len(set(named)) == len(regions)
    assert all(wanted in (None, name) for wanted, name in zip(regions, named, strict=True))


@pytest.mark.parametrize("n", [100, 101, 102])
def test_the_regions_of_distinct_theta_hold_equal_numbers_of_pairs(n):
    # the k-th least θ is k/7, so the names of the regions give the number of pairs below each
    theta = np.random.default_rng(0).permutation(np.arange(n) / 7)
    ax = fab.plot.pvalues_at(np.zeros(n), theta, regions=5)
    ends = [text for text in _legend(ax) if text.startswith("θ")]
    lows = [float(text.split()[2]) for text in ends]
    sizes = np.diff([*np.rint(np.array(lows) * 7), n])
    assert set(sizes) <= {n // 5, n // 5 + 1}
    # and one entry for the bands of counts that differ by one
    assert [text for text in _legend(ax) if "band," in text] == [f"95% band, {n // 5} pairs"]


def _bands(ax):
    # the style of the line of each band in the legend
    entries = zip(*ax.get_legend_handles_labels(), strict=True)
    return {label: line._dash_pattern for line, label in entries if "% band" in label}


def test_each_distinct_band_about_nominal_has_its_own_line_and_name():
    def report(n, k):
        levels = np.arange(1, k + 1) / (k + 1)
        return fab.ExpectedCoverageReport(levels, levels, levels - 0.01, levels + 0.01, n)

    pairs, levels = ((3000, 3), (300, 3), (3000, 3)), ((3000, 3), (3000, 19))
    names = {
        pairs: ["95% band, 3000 pairs", "95% band, 300 pairs"],
        levels: ["95% band, 3000 pairs, 3 levels", "95% band, 3000 pairs, 19 levels"],
    }
    for reports, wanted in names.items():
        ax = None
        for i, each in enumerate(reports):
            ax = report(*each).plot(difference=True, ax=ax, label=f"method {i}")
        assert [text for text in _legend(ax) if "% band" in text] == wanted
        assert len(set(map(str, _bands(ax).values()))) == len(wanted)
    # both edges reach the levels 0 and 1
    for edge in ax.lines[1:3]:
        np.testing.assert_array_equal(edge.get_xydata()[[0, -1]], [[0, 0], [1, 0]])
    # regions of unequal numbers of pairs, which their names then give
    theta = np.repeat([0.0, 1, 2], [400, 250, 150])
    ax = fab.plot.pvalues_at(np.linspace(0, 1, 800), theta)
    wanted = [f"95% band, {size} pairs" for size in (150, 250, 400)]
    assert [text for text in _legend(ax) if "% band" in text] == wanted
    assert len(set(map(str, _bands(ax).values()))) == 3
    assert "θ = 1, 250 pairs" in _legend(ax)


@pytest.mark.parametrize(("n", "regions"), [(30, 1), (300, 1), (300, 6)])
def test_the_band_of_p_values_holds_all_the_curves_of_uniform_ones_in_95_percent_of_samples(
    n, regions
):
    rng, samples = np.random.default_rng(1), 20_000
    tail = _tail(n, 0.05 / regions)
    lower, upper = _clopper_pearson(np.arange(n + 1), n, tail)
    levels = np.arange(1, 100) / 100
    covered = rng.multinomial(n, np.full(100, 0.01), size=samples).cumsum(axis=1)[:, :-1]
    outside = ((upper[covered] < levels) | (lower[covered] > levels)).any(axis=1)
    miss = 0.05 / regions
    error = 4 * np.sqrt(miss * (1 - miss) / samples)
    # the counts are discrete, so the band can hold more than it must
    assert 0.8 * miss - error < outside.mean() < miss + error


def test_the_conservative_p_values_of_a_discrete_statistic_are_not_marked():
    # evenly spaced in each third of θ
    uniform = np.tile((np.arange(1_000) + 0.5) / 1_000, 3)
    theta = np.linspace(-1, 1, 3_000)
    assert not fab.plot.pvalues_at(uniform, theta).collections
    # P(p ≤ α) ≤ α with equality at the multiples of 1/5
    ax = fab.plot.pvalues_at(np.ceil(5 * uniform) / 5, theta)
    assert not ax.collections
    assert max(np.max(line.get_ydata()) for line in ax.lines) > 0.1


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda: fab.plot.pvalues(fab.PValues(np.ones((1, 729)), REGULAR[3])),
            "one or two dimensions",
        ),
        (lambda: fab.plot.compare({}), "at least one"),
        (lambda: fab.plot.pairs([]), "at least one"),
        (
            lambda: fab.plot.pairs([_report("coverage", [0]), _report("coverage", [1], 0.68)]),
            "one level",
        ),
        (
            lambda: fab.plot.pairs([_report("coverage", [0, 1]), _report("coverage", [1, 0])]),
            "one per panel",
        ),
        (
            lambda: fab.plot.pairs([_report("power", [0, 1, 2])]),
            "PowerReport must be over 1 or 2 axes",
        ),
        (
            lambda: fab.plot.pairs([_report("power", [0]), _report("power", [0])]),
            "one per panel",
        ),
        (
            lambda: fab.plot.pairs([_report("power", [1])], ax=plt.subplots(2, 2)[1]),
            "\\(3, 2\\) array",
        ),
        (lambda: _sets(REGULAR[3], [1.0], 0.9).plot(subset=[0, 3]), "by index, 0 to 2; got"),
        (lambda: _sets(REGULAR[3], [1.0], 0.9).plot(subset=["a"]), "subset must hold"),
        (lambda: _sets(REGULAR[3], [1.0], 0.9).plot(subset=[1, 1]), "distinct parameters"),
        (lambda: _sets(REGULAR[3], [1.0], 0.9).plot(subset=[]), "subset must hold"),
        (lambda: _sets(REGULAR[2], [1.0], 0.9).plot(subset=[True, False]), "subset must hold"),
        (lambda: fab.plot.pvalues_at([0.5, 0.5], [[0.0]]), "pvalues must have shape \\(1,\\)"),
        (lambda: fab.plot.pvalues_at([1.5], [[0.0]]), "pvalues must be finite and in \\[0, 1\\]"),
        (
            lambda: fab.plot.pvalues_at([0.5], [[0.0, 1.0]]),
            r"got 2 columns; pass one of them, theta\[:, \[j\]\], with its name as name=",
        ),
        (lambda: fab.plot.pvalues_at([0.5], [[0.0]], regions=7), "regions must be at most 6"),
        (lambda: fab.plot.sets(_sets(REGULAR[1], [1.0], 0.9), 1), "one of the 1 observations"),
        (
            lambda: fab.plot.compare({"a": _sets(REGULAR[1], [1, 2], [0.68, 0.95])}),
            "level is required",
        ),
        (
            lambda: fab.plot.compare(
                {"a": _sets(REGULAR[1], [1], 0.9), "b": _sets(REGULAR[2], [1], 0.9)}
            ),
            "one dimension",
        ),
        (lambda: fab.plot.sets(_sets(REGULAR[3], [1], 0.9), ax=plt.gca()), "\\(3, 3\\) array"),
        (lambda: fab.plot.style("sepia"), "theme must be one of"),
        (
            lambda: _sets(REGULAR[2], [1.0], 0.9).plot(points=[0.5]),
            "points must have shape \\(n, 2\\)",
        ),
        (
            lambda: fab.plot.compare({"a": _sets(REGULAR[1], [1.0], 0.9)}, color={"b": "bayes"}),
            "color must be by the names of methods",
        ),
        (
            lambda: fab.plot.compare({str(j): _sets(REGULAR[2], [1.0], 0.9) for j in range(4)}),
            "at most 3 in two dimensions",
        ),
    ],
)
def test_invalid_plot_inputs_raise_naming_the_argument(call, match):
    with pytest.raises(ValueError, match=match):
        call()


@pytest.mark.parametrize(
    ("reports", "match"),
    [
        ([_sets(REGULAR[1], [1.0], 0.9)], "CoverageReport and PowerReport, got ConfidenceSets"),
        (_report("coverage", [0]), "a sequence of reports, got one report"),
    ],
)
def test_pairs_refuse_what_is_not_a_sequence_of_reports(reports, match):
    with pytest.raises(TypeError, match=match):
        fab.plot.pairs(reports)
