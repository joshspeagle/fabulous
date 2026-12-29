"""The plots (spec §12, test-plan §12): each draws on the Agg backend and returns its axis."""

import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import QuadMesh

import fabulous as fab
from fabulous._brand import FILL, THEMES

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


def test_one_dimensional_sets_draw_each_level_as_the_cells_of_its_interval():
    # the widest set holds the whole grid, whose end cells are clipped to its bounds
    sets = _sets(REGULAR[1], [1.0, 2.0, 5.0], [0.68, 0.9, 0.99])
    ax = sets.plot()
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("θ1", "level")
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
        assert [text.get_text() for text in ax.get_legend().get_texts()] == ["narrow", "wide"]


@pytest.mark.parametrize("p", [1, 2])
def test_compare_names_its_axes_by_the_grids_names(p):
    grid = fab.Grid.regular([[-3, 3]] * p, 21, names=["a", "b"][:p])
    ax = fab.plot.compare({"one": _sets(grid, [1.0], 0.9)})
    assert (ax.get_xlabel(), ax.get_ylabel()) == (("a", "") if p == 1 else ("a", "b"))


def test_a_two_dimensional_coverage_report_rings_its_undercovered_theta():
    theta = np.random.default_rng(0).uniform(-1, 1, size=(20, 2))
    estimate = np.linspace(0.7, 0.95, 20)
    report = fab.CoverageReport(theta, estimate, estimate - 0.05, estimate + 0.05, 0.9)
    ring = report.plot().collections[-1]
    np.testing.assert_array_equal(ring.get_offsets(), report.undercovered())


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
    points, ring = two.plot(ax=axes[1]).collections[:2]
    band, below = axes[0].collections
    estimated, nominal = (matplotlib.colors.to_rgba(line.get_color()) for line in axes[0].lines)
    assert tuple(band.get_edgecolor()[0]) == colors["frequentist"]
    assert estimated == colors["frequentist"]
    assert nominal == colors["nominal"]
    # the estimates whose upper band is below 0.9 are marked in the alert color
    marked = one.estimate[one.upper < 0.9]
    np.testing.assert_array_equal(below.get_offsets(), np.c_[one.undercovered(), marked])
    assert tuple(below.get_facecolor()[0]) == colors["alert"]
    assert tuple(ring.get_edgecolor()[0]) == colors["alert"]
    # the least covered θ is drawn in a tint, not in the background
    assert colors["background"] not in map(tuple, points.get_facecolors())


def test_expected_coverage_draws_the_levels_below_their_interval_in_the_alert_color():
    report = fab.ExpectedCoverageReport([0.5, 0.9], [0.5, 0.85], [0.45, 0.82], [0.55, 0.88], 500)
    ax = report.plot()
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("nominal level", "expected coverage")
    colors = {role: matplotlib.colors.to_rgba(hex) for role, hex in THEMES["light"].items()}
    drawn = {
        matplotlib.colors.to_rgba(container.lines[0].get_color()): container.lines[0].get_xdata()
        for container in ax.containers
    }
    assert drawn.keys() == {colors["frequentist"], colors["alert"]}
    np.testing.assert_array_equal(drawn[colors["alert"]], report.undercovered())
    np.testing.assert_array_equal(drawn[colors["frequentist"]], [0.5])


@pytest.mark.parametrize(
    ("report", "drawn"),
    [
        (
            fab.CoverageReport([[0.0], [1.0]], [0.9, 0.7], [0.85, 0.6], [0.95, 0.8], 0.9),
            {"band", "estimate", "nominal", "below nominal"},
        ),
        (
            fab.ExpectedCoverageReport([0.5, 0.9], [0.5, 0.8], [0.4, 0.7], [0.6, 0.85], 50),
            {"estimate", "nominal", "below nominal"},
        ),
    ],
    ids=["coverage", "expected_coverage"],
)
def test_the_legend_of_a_coverage_names_the_nominal_level_and_the_estimates_below_it(report, drawn):
    assert {text.get_text() for text in report.plot().get_legend().get_texts()} == drawn


@pytest.mark.parametrize(
    ("kind", "quantity"), [(fab.CoverageReport, "coverage"), (fab.PowerReport, "expected volume")]
)
def test_a_report_names_its_quantity_on_the_axis_or_the_colorbar(kind, quantity):
    values = [0.9, 0.7], [0.85, 0.6], [0.95, 0.8]
    assert kind([[0.0], [1.0]], *values, 0.9).plot().get_ylabel() == quantity
    points = kind([[0.0, 2.0], [1.0, 3.0]], *values, 0.9).plot().collections[0]
    assert points.colorbar.ax.get_ylabel() == quantity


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
    shades = fab.plot._sequential(ax)(np.array([3, 4, 1, 3]) / 4)
    for bars, shade in zip(ax.collections, shades, strict=True):
        np.testing.assert_allclose(bars.get_facecolor()[0], shade)
        frequentist = matplotlib.colors.to_rgba(THEMES["light"]["frequentist"])
        assert tuple(bars.get_edgecolor()[0]) == frequentist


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
    ax = fab.plot.compare(methods)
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
    np.testing.assert_allclose(key.cmap.colors, fab.plot._sequential(ax)(np.arange(1, 4) / 3))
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
    keys = {axes[i, j].collections[0].colorbar.ax.get_ylabel() for i, j in [(2, 0), (0, 2)]}
    assert keys == {"coverage", "expected volume"}


def test_pairs_ring_the_undercovered_theta_in_the_panels_order_of_the_axes():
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
    assert not len(axes[1, 0].collections[1].get_offsets())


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
            lambda: fab.plot.pairs([_report("coverage", [0]), _report("power", [1])]),
            "PowerReport must be over 2 axes",
        ),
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
