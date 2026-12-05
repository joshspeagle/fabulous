import numpy as np
import pytest

import fabulous as fab

from . import cases

# deterministic float64 arithmetic on both sides (test-plan §5)
TOLERANCE = cases.TOLERANCE


@pytest.fixture(scope="module")
def recorded():
    with np.load(cases.OUTPUTS) as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="module")
def data():
    return cases.inputs()


def _given(values):
    # moments looked up by observation: x holds the row index of each observation
    return lambda x: values[np.asarray(x)[:, 0].astype(int)]


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE)


def test_waldo_from_moments_reproduces_lf2i_in_one_dimension(recorded, data):
    statistic = fab.Waldo.from_moments(_given(data["mean_1d"]), _given(data["var_1d"]))
    x = np.arange(8)[:, None]
    _close(statistic.paired(x, data["theta_1d"]), recorded["waldo_1d_pairs"][:, 0])
    _close(statistic.grid(x, data["grid_1d"]), recorded["waldo_1d_grid"])


def test_waldo_from_moments_reproduces_lf2i_in_two_dimensions(recorded, data):
    statistic = fab.Waldo.from_moments(_given(data["means_2d"][:, 0]), _given(data["covs_2d"]))
    x = np.arange(5)[:, None]
    _close(statistic.paired(x, data["theta_2d"]), recorded["waldo_2d_pairs"])
    # lf2i lays the grid out as (n_obs * n_grid, 1), observation-major
    _close(statistic.grid(x, data["grid_2d"]), recorded["waldo_2d_grid"].reshape(5, -1))


def test_the_square_root_of_waldo_reproduces_lf2i_sqrt_waldo(recorded, data):
    # SqrtWaldo is not kept: a monotone transform gives the same Neyman sets (DECISIONS #22)
    statistic = fab.Waldo.from_moments(_given(data["mean_1d"]), _given(data["var_1d"]))
    x = np.arange(8)[:, None]
    _close(np.sqrt(statistic.paired(x, data["theta_1d"])), recorded["sqrt_waldo_1d_pairs"][:, 0])
    _close(np.sqrt(statistic.grid(x, data["grid_1d"])), recorded["sqrt_waldo_1d_grid"])


def test_posterior_statistics_reproduce_lf2i_with_the_orientation_negated(recorded, data):
    # the legacy fixture is GaussianMean's conjugate posterior with these scales
    model = fab.examples.GaussianMean(sigma=cases.NOISE, prior_scale=cases.PRIOR_SCALE)
    for name, statistic in (
        ("posterior", fab.LogPosterior(model.posterior)),
        ("posterior_prior_ratio", fab.PosteriorRatio(model.posterior, model.prior)),
    ):
        _close(statistic.paired(data["x"], data["theta"]), -recorded[f"{name}_pairs"])
        _close(statistic.grid(data["x"], data["grid_1d"]), -recorded[f"{name}_grid"])
