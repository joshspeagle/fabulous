"""The plots (spec §12, test-plan §12): each draws on the Agg backend and returns its axis."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import fabulous as fab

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


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: fab.plot.pvalues(fab.PValues(np.ones((1, 729)), REGULAR[3])), "one or two"),
        (lambda: fab.plot.compare({}), "at least one"),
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
    ],
)
def test_invalid_plot_inputs_raise_naming_the_argument(call, match):
    with pytest.raises(ValueError, match=match):
        call()
