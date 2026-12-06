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


REGULAR = {
    p: fab.Grid.regular([[-3, 3]] * p, 61 if p == 1 else 21 if p == 2 else 9) for p in (1, 2, 3)
}
SAMPLED = {p: fab.Grid(np.random.default_rng(p).uniform(-3, 3, size=(200, p))) for p in (1, 2, 3)}


def test_one_dimensional_sets_draw_each_level_as_the_cells_of_its_interval():
    sets = _sets(REGULAR[1], [1.0, 2.0], [0.68, 0.95])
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
def test_pvalues_and_compare_draw_one_and_two_dimensions(grids, p):
    grid = grids[p]
    values = np.exp(-np.sum(grid.points**2, axis=1))[None]
    assert fab.PValues(values, grid).plot().get_xlabel() == "θ1"
    methods = {"narrow": _sets(grid, [1.0], 0.9), "wide": _sets(grid, [2.0], 0.9)}
    fab.plot.compare(methods)


@pytest.mark.parametrize("p", [1, 2])
def test_reports_draw_their_estimate_and_band(p):
    theta = np.random.default_rng(0).uniform(-1, 1, size=(20, p))
    estimate = np.linspace(0.7, 0.95, 20)
    fab.CoverageReport(theta, estimate, estimate - 0.05, estimate + 0.05, 0.9).plot()
    fab.PowerReport(theta, 2 + estimate, 1.9 + estimate, 2.1 + estimate, 0.9).plot()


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
