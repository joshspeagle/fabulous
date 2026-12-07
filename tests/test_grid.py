import numpy as np
import pytest
import torch
from scipy import stats

import fabulous as fab


def test_regular_grid_includes_both_bounds_with_the_last_axis_fastest():
    grid = fab.Grid.regular([[0, 1], [10, 12]], n=[2, 3])
    assert grid.shape == (2, 3)
    np.testing.assert_array_equal(grid.spacing, [1.0, 1.0])
    np.testing.assert_array_equal(
        grid.points, [[0, 10], [0, 11], [0, 12], [1, 10], [1, 11], [1, 12]]
    )
    np.testing.assert_array_equal(grid.bounds, [[0, 1], [10, 12]])


def test_regular_grid_accepts_a_pair_of_bounds_and_one_count_for_one_parameter():
    grid = fab.Grid.regular([-1, 1], n=5)
    assert grid.dim == 1
    np.testing.assert_allclose(grid.points[:, 0], np.linspace(-1, 1, 5))


@pytest.mark.parametrize(
    ("bounds", "n", "match"),
    [
        ([[0, 1]], 1, "at least 2"),
        ([[0, 1]], 2.5, "n must be"),
        ([[0, 1], [0, 1]], [3, 3, 3], "n must be"),
        ([[1, 0]], 3, "lower < upper"),
        ([[0, np.inf]], 3, "finite"),
        ([0, 1, 2], 3, "shape"),
        ([["a", "b"]], 3, "bounds must be an array of numbers"),
    ],
)
def test_invalid_regular_grids_raise_naming_the_argument(bounds, n, match):
    with pytest.raises((ValueError, TypeError), match=match):
        fab.Grid.regular(bounds, n)


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (lambda: fab.Grid.regular([0, 5], 6), [[-np.inf, np.inf]]),
        (lambda: fab.Grid.regular([0, 5], 6, support=[0, np.inf]), [[0, np.inf]]),
        (lambda: fab.Grid([[1.0], [2.0]], support=[0, 2]), [[0, 2]]),
        (lambda: fab.Grid.sample(stats.uniform(0, 1), 5, rng=0, support=[0, 1]), [[0, 1]]),
    ],
)
def test_every_constructor_takes_a_support_unbounded_by_default(make, expected):
    np.testing.assert_array_equal(make().support, expected)


@pytest.mark.parametrize(
    ("support", "match"),
    [
        ([1, np.inf], "contain the grid's bounds"),
        ([0, 4], "contain the grid's bounds"),
        ([np.nan, 6], "contain the grid's bounds"),
        ([[0, 6], [0, 6]], r"shape \(1, 2\)"),
    ],
)
def test_a_support_that_does_not_contain_the_grid_raises(support, match):
    with pytest.raises(ValueError, match=match):
        fab.Grid.regular([0, 5], 6, support=support)


def test_points_are_read_only_and_independent_of_the_input():
    points = np.zeros((3, 2))
    grid = fab.Grid(points)
    points[0, 0] = 1.0
    assert grid.points[0, 0] == 0.0
    with pytest.raises(ValueError, match="read-only"):
        grid.points[0, 0] = 1.0


@pytest.mark.parametrize("scale", [1.0, 1e308])
def test_weights_are_normalized_to_sum_to_one_even_when_their_sum_overflows(scale):
    grid = fab.Grid([[0.0], [1.0]], weights=[scale / 3, scale])
    np.testing.assert_allclose(grid.weights, [0.25, 0.75])


@pytest.mark.parametrize("weights", [[1.0], [1.0, -1.0], [0.0, 0.0], [1.0, np.nan]])
def test_invalid_weights_raise(weights):
    with pytest.raises(ValueError, match="weights"):
        fab.Grid([[0.0], [1.0]], weights=weights)


@pytest.mark.parametrize(
    ("names", "error"), [(["a"], ValueError), (["a", "a"], ValueError), (["a", 1], TypeError)]
)
def test_names_must_be_one_distinct_string_per_parameter(names, error):
    with pytest.raises(error, match="names"):
        fab.Grid(np.zeros((1, 2)), names=names)


class _FabStylePrior:
    def sample(self, m, *, rng):
        return rng.uniform(size=(m, 2))


@pytest.mark.parametrize(
    "dist",
    [stats.norm(0, 1), _FabStylePrior(), lambda m, rng: rng.normal(size=(m, 3))],
    ids=["scipy", "sample-method", "callable"],
)
def test_sampled_grids_are_reproducible_from_the_seed(dist):
    first = fab.Grid.sample(dist, 50, rng=1)
    np.testing.assert_array_equal(first.points, fab.Grid.sample(dist, 50, rng=1).points)
    assert not np.array_equal(first.points, fab.Grid.sample(dist, 50, rng=2).points)
    assert len(first) == 50


def test_sampling_a_torch_distribution_is_reproducible():
    prior = torch.distributions.Uniform(torch.zeros(2), torch.ones(2))
    first = fab.Grid.sample(prior, 20, rng=3)
    np.testing.assert_array_equal(first.points, fab.Grid.sample(prior, 20, rng=3).points)
    assert first.points.shape == (20, 2)


def test_a_sampler_returning_the_wrong_count_raises():
    with pytest.raises(ValueError, match="returned 3 points, expected 5"):
        fab.Grid.sample(lambda m, rng: np.zeros((3, 1)), 5)


def test_a_single_multivariate_draw_is_one_point():
    grid = fab.Grid.sample(stats.multivariate_normal([0.0, 0.0]), 1, rng=0)
    assert grid.points.shape == (1, 2)
