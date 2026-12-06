"""The plots (spec §12, test-plan §12): each draws on the Agg backend and returns its axis."""

import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import fabulous as fab
from fabulous._brand import THEMES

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
    assert fab.PValues(values, grid).plot().get_xlabel() == "a"


@pytest.mark.parametrize("grids", [REGULAR, SAMPLED], ids=["regular", "sampled"])
@pytest.mark.parametrize("p", [1, 2])
def test_compare_draws_one_entry_per_method(grids, p):
    methods = {"narrow": _sets(grids[p], [1.0], 0.9), "wide": _sets(grids[p], [2.0], 0.9)}
    ax = fab.plot.compare(methods)
    if p == 1:
        assert [label.get_text() for label in ax.get_yticklabels()] == ["narrow", "wide"]
    else:
        assert [text.get_text() for text in ax.get_legend().get_texts()] == ["narrow", "wide"]


def test_a_two_dimensional_coverage_report_rings_its_undercovered_theta():
    theta = np.random.default_rng(0).uniform(-1, 1, size=(20, 2))
    estimate = np.linspace(0.7, 0.95, 20)
    report = fab.CoverageReport(theta, estimate, estimate - 0.05, estimate + 0.05, 0.9)
    ring = report.plot().collections[-1]
    np.testing.assert_array_equal(ring.get_offsets(), report.undercovered())


@pytest.mark.parametrize("theme", sorted(THEMES))
def test_coverage_draws_each_role_in_its_color_of_the_style(theme):
    colors = {role: matplotlib.colors.to_rgba(hex) for role, hex in THEMES[theme].items()}
    theta = np.linspace(-1, 1, 20)
    estimate = np.linspace(0.7, 0.95, 20)
    with matplotlib.rc_context(fab.plot.style(theme)):
        one = fab.CoverageReport(theta[:, None], estimate, estimate - 0.05, estimate + 0.05, 0.9)
        ax = one.plot()
        # "C0" is stored as a name, resolved by the style in force
        estimated, nominal = (matplotlib.colors.to_rgba(line.get_color()) for line in ax.lines)
        two = fab.CoverageReport(np.c_[theta, theta], estimate, estimate, estimate, 0.9)
        ring = two.plot().collections[-1]
    assert tuple(ax.collections[0].get_edgecolor()[0]) == colors["frequentist"]
    assert estimated == colors["frequentist"]
    assert nominal == colors["nominal"]
    assert tuple(ring.get_edgecolor()[0]) == colors["alert"]


def test_compare_leaves_the_alert_color_to_under_coverage():
    methods = {name: _sets(REGULAR[1], [1.0], 0.9) for name in "abcde"}
    with matplotlib.rc_context(fab.plot.style()):
        ax = fab.plot.compare(methods)
    alert = matplotlib.colors.to_rgba(THEMES["light"]["alert"])
    assert all(tuple(rows.get_facecolor()[0]) != alert for rows in ax.collections)


@pytest.mark.filterwarnings("ignore::fabulous.GridWarning")  # sets at the boundary, by design
def test_compare_on_a_regular_grid_fills_every_cell_of_each_set_even_the_whole_grid():
    grid = REGULAR[2]
    edge = (grid.points[:, 0] >= 2)[None, None]
    methods = {"all": _sets(grid, [10.0], 0.9), "edge": fab.ConfidenceSets(edge, grid, 0.9)}
    ax = fab.plot.compare(methods)
    filled = sorted(int(mesh.get_array().count()) for mesh in ax.collections)
    assert filled == sorted(int(each.mask.sum()) for each in methods.values())


def test_compare_on_a_sampled_grid_draws_the_smaller_set_over_the_larger():
    grid = SAMPLED[2]
    ax = fab.plot.compare({"narrow": _sets(grid, [1.0], 0.9), "wide": _sets(grid, [2.0], 0.9)})
    narrow = _sets(grid, [1.0], 0.9).mask.sum()
    assert len(ax.collections[-1].get_offsets()) == narrow


def test_projected_points_of_a_sampled_grid_draw_the_deepest_last():
    axes = fab.plot.sets(_sets(SAMPLED[3], [1.5, 2.5], [0.68, 0.95]))
    depth = axes[1, 0].collections[0].get_array()
    assert (np.diff(depth) >= 0).all()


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


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda: fab.plot.pvalues(fab.PValues(np.ones((1, 729)), REGULAR[3])),
            "one or two dimensions",
        ),
        (lambda: fab.plot.compare({}), "at least one"),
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
    ],
)
def test_invalid_plot_inputs_raise_naming_the_argument(call, match):
    with pytest.raises(ValueError, match=match):
        call()
