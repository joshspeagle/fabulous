import functools
import inspect
import pickle

import numpy as np
import pytest
import torch
from scipy import special, stats

import fabulous as fab
from tests.exact_coverage import ExactRatio

MODEL = fab.examples.GaussianMean(2)
# a 2-D grid that contains the posterior modes of the observations below
GRID = fab.Grid.regular([[-3, 3], [-3, 3]], 25)
# coarser grids where many small batches are evaluated
REFERENCE = fab.Grid.regular([[-3, 3], [-3, 3]], 5)
SMALL_GRID = fab.Grid.regular([[-3, 3], [-3, 3]], 4)
X = np.random.default_rng(0).normal(size=(5, 2))
THETA = np.random.default_rng(1).normal(size=(5, 2))
# two float64 computations of one value in a different order agree to a few units in the
# last place (about 1e-15 relative); 1e-12 leaves room for the cancellation in a sum of
# log densities of size 10 while still failing on any change of formula
ROUNDING = 1e-12


POSTERIOR = MODEL.posterior
STATISTICS = {
    "fn": fab.Statistic(lambda theta, x: np.sum((x - theta) ** 2, axis=1)),
    "log_posterior": fab.LogPosterior(POSTERIOR),
    "posterior_ratio": fab.PosteriorRatio(POSTERIOR, MODEL.prior),
    "waldo_moments": fab.Waldo.from_moments(POSTERIOR.mean, POSTERIOR.cov),
    "acore": fab.ACORE(ExactRatio(MODEL), reference=REFERENCE),
    "bff": fab.BFF(ExactRatio(MODEL), reference=REFERENCE),
}


def test_the_posterior_statistics_match_the_exact_values_of_gaussian_mean():
    # the example computes λ in closed form; agreement to rounding error, 1e-10
    values = {
        "log_posterior": MODEL.evaluate(THETA, X, statistic="log_posterior"),
        "waldo_moments": MODEL.evaluate(THETA, X, statistic="waldo"),
        "posterior_ratio": MODEL.prior.log_prob(THETA) - MODEL.posterior.log_prob(THETA, X),
    }
    for name, expected in values.items():
        np.testing.assert_allclose(STATISTICS[name].paired(THETA, X), expected, rtol=1e-10)


def test_acore_and_bff_take_the_maximum_and_the_log_mean_over_the_reference():
    ratio = ExactRatio(MODEL)
    log_ratio = ratio.log_ratio(THETA, X)
    reference = np.stack(
        [ratio.log_ratio(np.broadcast_to(t, X.shape), X) for t in REFERENCE.points], 1
    )
    np.testing.assert_allclose(
        STATISTICS["acore"].paired(THETA, X), reference.max(axis=1) - log_ratio, rtol=1e-10
    )
    # moderate values: the direct log of the mean of exponentials is exact enough here
    bff = np.log(np.mean(np.exp(reference), axis=1)) - log_ratio
    np.testing.assert_allclose(STATISTICS["bff"].paired(THETA, X), bff, rtol=1e-10)


def test_acore_and_bff_with_one_reference_point_reduce_to_the_log_ratio_difference():
    ratio, point = ExactRatio(MODEL), np.array([[0.5, -0.5]])
    expected = ratio.log_ratio(np.repeat(point, 5, 0), X) - ratio.log_ratio(THETA, X)
    for statistic in (fab.ACORE, fab.BFF):
        values = statistic(ratio, reference=point).paired(THETA, X)
        np.testing.assert_allclose(values, expected, rtol=ROUNDING)


def test_bff_weights_the_reference_by_the_grid_weights():
    ratio = ExactRatio(MODEL)
    points = np.array([[0.0, 0.0], [1.0, 1.0]])
    weighted = fab.BFF(ratio, reference=fab.Grid(points, weights=[3.0, 1.0]))
    reference = np.stack([ratio.log_ratio(np.broadcast_to(p, X.shape), X) for p in points], 1)
    expected = special.logsumexp(reference, b=[0.75, 0.25], axis=1) - ratio.log_ratio(THETA, X)
    np.testing.assert_allclose(weighted.paired(THETA, X), expected, rtol=ROUNDING)


@pytest.mark.parametrize("name", STATISTICS)
def test_grid_equals_paired_on_the_cartesian_product(name):
    statistic = STATISTICS[name]
    n, m = len(X), len(GRID)
    paired = statistic.paired(np.tile(GRID.points, (n, 1)), np.repeat(X, m, axis=0))
    np.testing.assert_allclose(statistic.grid(GRID, X), paired.reshape(n, m), rtol=ROUNDING)


@pytest.mark.parametrize("name", STATISTICS)
@pytest.mark.parametrize("batch_size", [1, 7, None])
def test_results_do_not_depend_on_the_batch_size(name, batch_size):
    statistic = STATISTICS[name]
    np.testing.assert_array_equal(
        statistic.grid(SMALL_GRID, X, batch_size=batch_size), statistic.grid(SMALL_GRID, X)
    )
    np.testing.assert_array_equal(
        statistic.paired(THETA, X, batch_size=batch_size), statistic.paired(THETA, X)
    )


@pytest.mark.parametrize("name", ["log_posterior", "posterior_ratio", "waldo_moments", "acore"])
def test_the_statistic_is_smallest_at_the_grid_point_nearest_the_mode(name):
    # S1: larger means less agreement. The posterior statistics are smallest at the
    # posterior mode kx (Waldo, the log posterior) or the maximum likelihood x (the
    # posterior-to-prior ratio and ACORE, whose ratio is the likelihood up to x alone)
    x = np.array([[0.4, -1.1]])
    mode = MODEL.shrinkage * x if name in ("log_posterior", "waldo_moments") else x
    nearest = np.argmin(np.sum((GRID.points - mode) ** 2, axis=1))
    assert np.argmin(STATISTICS[name].grid(GRID, x)[0]) == nearest


def test_larger_means_agreement_negates_the_function():
    def fn(theta, x):
        return np.sum(x * theta, axis=1)

    agreement = fab.Statistic(fn, larger_means="agreement")
    np.testing.assert_array_equal(agreement.paired(THETA, X), -fn(THETA, X))
    with pytest.raises(ValueError, match="larger_means must be"):
        fab.Statistic(fn, larger_means="smaller")


def test_posterior_ratio_stays_finite_where_the_densities_underflow():
    # regression for D-20: lf2i computed log(exp(a) / exp(b)), which is nan at a ≈ −750
    class Posterior:
        def log_prob(self, theta, x):
            return np.full(len(theta), -745.0)

    class Prior:
        def log_prob(self, theta):
            return np.full(len(theta), -750.0)

    statistic = fab.PosteriorRatio(Posterior(), Prior())
    np.testing.assert_array_equal(statistic.paired(THETA, X), np.full(5, -5.0))


def test_a_theta_outside_the_prior_support_has_an_infinite_statistic():
    # adding log π(θ) = −inf would give −inf, accepting θ at every level, or NaN where the
    # posterior is also zero; such a θ is ruled out instead
    class Posterior:
        def log_prob(self, theta, x):
            return np.where(theta[:, 0] > 1, -np.inf, 0.0)

    statistic = fab.PosteriorRatio(Posterior(), stats.uniform(0, 1))
    values = statistic.paired([[0.5], [1.5], [-0.5]], np.zeros((3, 1)))
    np.testing.assert_array_equal(values, [0.0, np.inf, np.inf])


def test_a_multivariate_scipy_prior_works_at_a_single_point():
    # SciPy's logpdf returns a scalar for one point of a multivariate distribution
    statistic = fab.PosteriorRatio(MODEL.posterior, stats.multivariate_normal(np.zeros(2)))
    single = statistic.paired(THETA[:1], X[:1])
    np.testing.assert_allclose(single, statistic.paired(THETA, X)[:1], rtol=ROUNDING)


def test_a_prior_from_scipy_or_pytorch_gives_the_same_ratio():
    model = fab.examples.GaussianMean()
    x, theta = X[:, :1], THETA[:, :1]
    expected = fab.PosteriorRatio(model.posterior, model.prior).paired(theta, x)
    for prior in (
        stats.norm(0, model.prior_scale),
        torch.distributions.Normal(torch.tensor(0.0, dtype=torch.float64), model.prior_scale),
    ):
        statistic = fab.PosteriorRatio(model.posterior, prior)
        np.testing.assert_allclose(statistic.paired(theta, x), expected, rtol=ROUNDING)


def test_waldo_cholesky_path_agrees_with_explicit_inversion():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(4, 3, 3))
    cov, mean = a @ a.transpose(0, 2, 1) + 0.1 * np.eye(3), rng.normal(size=(4, 3))
    theta = rng.normal(size=(4, 3))
    statistic = fab.Waldo.from_moments(lambda x: mean, lambda x: cov)
    residual = mean - theta
    expected = np.einsum("ni,nij,nj->n", residual, np.linalg.inv(cov), residual)
    np.testing.assert_allclose(statistic.paired(theta, np.zeros((4, 1))), expected, rtol=1e-10)


def test_waldo_raises_on_a_covariance_that_is_not_positive_definite_naming_it():
    cov = np.stack([np.eye(2), np.eye(2), np.diag([1.0, -1.0])])
    statistic = fab.Waldo.from_moments(lambda x: np.zeros((len(x), 2)), lambda x: cov[: len(x)])
    with pytest.raises(ValueError, match="observation 2 is not positive definite"):
        statistic.grid(GRID, np.zeros((3, 1)))


def test_waldo_refuses_an_asymmetric_covariance_and_passes_the_rounding_of_float32():
    # an ill-conditioned precision matrix, whose inverse in float32 is asymmetric
    basis = np.linalg.qr(np.random.default_rng(0).normal(size=(10, 10)))[0]
    precision = torch.tensor((basis * np.geomspace(1, 1e5, 10)) @ basis.T, dtype=torch.float32)
    rounded = torch.linalg.inv(precision).numpy()
    assert not np.array_equal(rounded, rounded.T)
    factors = np.linalg.cholesky([np.eye(2), np.eye(2), [[1.0, 0.5], [0.5, 1.0]]])

    def waldo(cov):
        n, p = cov.shape[:2]
        moments = fab.Waldo.from_moments(
            lambda x: np.zeros((len(x), p)), lambda x: cov[x[:, 0].astype(int)]
        )
        return moments.paired(np.ones((n, p)), np.arange(n)[:, None], batch_size=1)

    assert np.isfinite(waldo(rounded[None])).all()
    with pytest.raises(ValueError, match="symmetric matrices, and that of observation 2 is not"):
        waldo(factors)


@pytest.mark.parametrize(
    ("mean", "cov", "message"),
    [
        (np.zeros((3, 3)), np.ones((3, 2)), r"mean\(x\) must have shape \(n, 2\)"),
        (np.zeros((3, 2)), np.ones((3, 2, 3)), r"cov\(x\) must return shape"),
    ],
)
def test_waldo_moments_of_the_wrong_shape_raise(mean, cov, message):
    statistic = fab.Waldo.from_moments(lambda x: mean, lambda x: cov)
    with pytest.raises(ValueError, match=message):
        statistic.paired(np.zeros((3, 2)), np.zeros((3, 1)))


@pytest.mark.parametrize("output", ["mean", "cov"])
def test_waldo_moments_with_a_row_per_observation_missing_raise(output):
    def mean(x):
        return np.zeros((len(x) - (output == "mean"), 2))

    def cov(x):
        return np.ones((len(x) - (output == "cov"), 2))

    statistic = fab.Waldo.from_moments(mean, cov)
    with pytest.raises(ValueError, match=rf"{output}\(x\) must return one row per observation"):
        statistic.paired(np.zeros((3, 2)), np.zeros((3, 1)))


def test_waldo_from_a_posterior_converges_to_the_exact_waldo():
    # with 20,000 draws the sample moments of N(kx, vI) have relative error about
    # √(2/20,000) = 0.01 in the variance, so λ agrees with the exact value to a few percent
    statistic = fab.Waldo(MODEL.posterior, n_samples=20_000)
    np.testing.assert_allclose(
        statistic.paired(THETA, X, rng=0), MODEL.evaluate(THETA, X, statistic="waldo"), rtol=0.05
    )


@pytest.mark.parametrize("batch_size", [1, 7, None])
def test_waldo_draws_follow_the_seed_and_not_the_batch_size(batch_size):
    statistic = fab.Waldo(MODEL.posterior, n_samples=50)
    reference = statistic.grid(GRID, X, rng=0)
    np.testing.assert_array_equal(statistic.grid(GRID, X, rng=0, batch_size=batch_size), reference)
    assert not np.array_equal(statistic.grid(GRID, X, rng=1), reference)
    paired = statistic.paired(THETA, X, rng=0)
    np.testing.assert_array_equal(statistic.paired(THETA, X, rng=0, batch_size=batch_size), paired)


def test_waldo_draws_once_per_observation_whatever_the_grid():
    class Recording:
        def __init__(self):
            self.sampled = []

        def log_prob(self, theta, x):
            return MODEL.posterior.log_prob(theta, x)

        def sample(self, n, x, *, rng):
            self.sampled.append(len(x))
            return MODEL.posterior.sample(n, x, rng=rng)

    posterior = Recording()
    fab.Waldo(posterior, n_samples=50).grid(GRID, X, rng=0, batch_size=7)
    assert sum(posterior.sampled) == len(X)


def test_a_reference_statistic_over_its_own_reference_equals_the_paired_values():
    # the grid that is the reference reuses its log ratios for both terms
    for name in ("acore", "bff"):
        statistic = STATISTICS[name]
        points = REFERENCE.points
        paired = statistic.paired(np.tile(points, (5, 1)), np.repeat(X, len(points), axis=0))
        np.testing.assert_allclose(
            statistic.grid(REFERENCE, X), paired.reshape(5, -1), rtol=ROUNDING, atol=ROUNDING
        )


def test_waldo_from_a_mean_alone_takes_a_unit_covariance():
    mean = MODEL.posterior.mean
    np.testing.assert_array_equal(
        fab.Waldo.from_moments(mean).grid(REFERENCE, X),
        fab.Waldo.from_moments(mean, lambda x: np.ones((len(x), 2))).grid(REFERENCE, X),
    )
    with pytest.raises(TypeError, match=r"cov must be a callable of x or None, got float"):
        fab.Waldo.from_moments(mean, 1.0)


@pytest.mark.parametrize("statistic", [fab.ACORE, fab.BFF])
def test_a_reference_statistic_without_reference_names_its_class(statistic):
    with pytest.raises(
        TypeError, match=rf"^{statistic.__name__}\.__init__\(\) missing .* 'reference'"
    ):
        statistic(ExactRatio(MODEL))


def test_waldo_needs_a_posterior_with_sample_and_two_draws():
    class LogProbOnly:
        def log_prob(self, theta, x):
            return np.zeros(len(theta))

    with pytest.raises(TypeError, match=r"Waldo\.from_moments"):
        fab.Waldo(LogProbOnly())
    with pytest.raises(ValueError, match="at least 2"):
        fab.Waldo(MODEL.posterior, n_samples=1)
    # two draws in two dimensions give a singular covariance
    with pytest.raises(ValueError, match="must exceed the parameter dimension 2"):
        fab.Waldo(MODEL.posterior, n_samples=2).paired(THETA, X, rng=0)


@pytest.mark.parametrize("weighted", [False, True])
def test_nuisance_references_profile_acore_and_average_bff_over_the_nuisance(weighted):
    # the second coordinate of GaussianMean(2) as the nuisance ν: the reference holds
    # (θ′, ν′), and the second term reduces log r̂(x; θ, ν) over the nuisance reference
    nu = np.linspace(-3, 3, 7)
    weights = np.linspace(1, 2, 7) if weighted else None
    nuisance = fab.Grid(nu[:, None], weights=weights)
    theta = THETA[:, :1]
    ratio = ExactRatio(MODEL)
    first = np.array([ratio.log_ratio(REFERENCE.points, np.repeat(x[None], 25, 0)) for x in X])
    second = np.array(
        [
            ratio.log_ratio(np.column_stack([np.full(7, t), nu]), np.repeat(x[None], 7, 0))
            for x, t in zip(X, theta[:, 0], strict=True)
        ]
    )
    b = np.full(7, 1 / 7) if weights is None else weights / weights.sum()
    expected = {
        "ACORE": first.max(axis=1) - second.max(axis=1),
        "BFF": special.logsumexp(first, axis=1, b=1 / 25) - special.logsumexp(second, axis=1, b=b),
    }
    for name, value in expected.items():
        statistic = getattr(fab, name)(ratio, reference=REFERENCE, nuisance_reference=nuisance)
        np.testing.assert_allclose(statistic.paired(theta, X), value, rtol=ROUNDING, atol=ROUNDING)
        on_grid = statistic.grid(theta, X)  # every observation at every θ
        np.testing.assert_allclose(np.diag(on_grid), value, rtol=ROUNDING, atol=ROUNDING)


def test_a_nuisance_reference_keeps_each_model_call_within_batch_size():
    # each pair costs one ratio evaluation per nuisance point, so a call of batch_size
    # pairs would hold batch_size · g of them
    sizes = []

    class Recording(ExactRatio):
        def log_ratio(self, theta, x):
            sizes.append(len(theta))
            return super().log_ratio(theta, x)

    statistic = fab.ACORE(
        Recording(MODEL), reference=REFERENCE, nuisance_reference=np.linspace(-1, 1, 10)
    )
    statistic.paired(np.repeat(THETA[:, :1], 10, axis=0), np.repeat(X, 10, axis=0), batch_size=40)
    statistic.grid(np.linspace(-1, 1, 9), X, batch_size=40)
    assert max(sizes) <= 40


def test_a_nuisance_reference_must_leave_parameters_of_interest():
    with pytest.raises(ValueError, match="must exceed the nuisance_reference"):
        fab.ACORE(ExactRatio(MODEL), reference=[0.0, 1.0], nuisance_reference=[0.0, 1.0])
    statistic = fab.ACORE(ExactRatio(MODEL), reference=REFERENCE, nuisance_reference=[0.0])
    with pytest.raises(ValueError, match="less 1 for the nuisance_reference"):
        statistic.paired(THETA, X)


def test_a_reference_of_another_dimension_raises_naming_reference():
    statistic = fab.ACORE(ExactRatio(MODEL), reference=[0.0, 1.0])
    with pytest.raises(ValueError, match="reference has dimension 1"):
        statistic.paired(THETA, X)
    with pytest.raises(ValueError, match="reference has dimension 1"):
        statistic.grid(GRID, X)


def test_a_nan_statistic_raises_naming_the_pair_or_grid_point():
    def fn(theta, x):
        values = np.zeros(len(theta))
        values[theta[:, 0] == 2.0] = np.nan
        return values

    statistic = fab.Statistic(fn)
    with pytest.raises(ValueError, match="NaN at pair 1"):
        statistic.paired([[0.0], [2.0], [0.0]], np.zeros((3, 1)))
    with pytest.raises(ValueError, match="NaN at observation 0 and grid point 2"):
        statistic.grid([0.0, 1.0, 2.0], np.zeros((2, 1)))
    infinite = fab.Statistic(lambda theta, x: np.full(len(theta), np.inf))
    assert np.isposinf(infinite.paired(np.zeros((2, 1)), np.zeros((2, 1)))).all()
    # −inf would accept θ at every level
    with pytest.raises(ValueError, match="-inf at pair 0"):
        fab.Statistic(infinite.fn, larger_means="agreement").paired([[0.0]] * 2, np.zeros((2, 1)))


def test_a_model_output_of_the_wrong_shape_raises_naming_the_method():
    class Posterior:
        def log_prob(self, theta, x):
            return np.zeros((len(theta), 1))

    with pytest.raises(ValueError, match=r"log_prob must return shape \(3,\)"):
        fab.LogPosterior(Posterior()).paired(np.zeros((3, 1)), np.zeros((3, 1)))


@pytest.mark.parametrize("name", STATISTICS)
def test_inputs_are_not_modified(name):
    x, theta, points = X.copy(), THETA.copy(), GRID.points.copy()
    STATISTICS[name].paired(theta, x)
    STATISTICS[name].grid(points, x)
    np.testing.assert_array_equal(x, X)
    np.testing.assert_array_equal(theta, THETA)
    np.testing.assert_array_equal(points, GRID.points)


def test_tensor_observations_give_the_same_values_as_numpy():

    def model(x):
        return torch.distributions.Independent(torch.distributions.Normal(x, 1.0), 1)

    statistic = fab.LogPosterior(model)
    x = X.astype(np.float32)
    from_tensor = statistic.grid(GRID, torch.from_numpy(x), batch_size=7)
    np.testing.assert_array_equal(from_tensor, statistic.grid(GRID, x, batch_size=7))


def test_a_statistic_round_trips_through_pickle():
    statistic = pickle.loads(pickle.dumps(STATISTICS["log_posterior"]))
    np.testing.assert_array_equal(
        statistic.grid(GRID, X), STATISTICS["log_posterior"].grid(GRID, X)
    )


@pytest.mark.parametrize(
    "cls", [fab.Statistic, fab.LogPosterior, fab.PosteriorRatio, fab.Waldo, fab.ACORE, fab.BFF]
)
def test_the_signature_of_a_statistic_lists_its_named_parameters(cls):
    # regression: the metaclass's (*args, **kwargs) was shown
    (_, *expected) = inspect.signature(cls.__init__).parameters.values()
    assert list(inspect.signature(cls).parameters.values()) == expected
    assert all(p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in expected)


def test_a_statistic_keeps_a_signature_of_its_own_and_one_of_arguments_only():
    class Own(fab.Statistic):
        __signature__ = inspect.signature(lambda scale: None)

    class Arguments(fab.Statistic):
        def __init__(*args):  # self is among them
            pass

    assert str(inspect.signature(Own)) == "(scale)"
    assert str(inspect.signature(Arguments)) == "(*args)"


def test_a_statistics_repr_names_its_type_and_non_default_arguments():
    model = fab.examples.GaussianMean()
    assert repr(fab.Waldo(model.posterior, n_samples=50)) == (
        "Waldo(posterior=_GaussianPosterior, n_samples=50)"
    )
    assert repr(fab.Statistic(model.evaluate, discrete=True)) == (
        "Statistic(fn=_Example.evaluate, discrete=True)"
    )
    assert repr(fab.examples.OnOff().statistic()) == (
        "Statistic(fn=partial(OnOff.evaluate, statistic='profile_likelihood_ratio'), discrete=True)"
    )
    assert repr(fab.Statistic(functools.partial(_Distance, scale=2.0))) == (
        "Statistic(fn=partial(_Distance, scale=2.0))"
    )


class _Distance:
    def __init__(self, theta, x, *, scale):
        self.value = scale * ((x - theta) ** 2).sum(axis=1)


def test_the_repr_of_a_subclass_that_renames_its_arguments_does_not_raise():
    class Scaled(fab.Statistic):
        def __init__(self, scale, *args, **options):
            super().__init__(lambda theta, x: scale * x[:, 0])
            self._scale = scale

    assert repr(Scaled(2.0)) == "Scaled()"
    assert repr(fab.Calibrator(Scaled(2.0))) == "Calibrator(statistic=Scaled())"


@pytest.mark.parametrize(
    "statistic",
    [
        fab.Waldo(fab.examples.GaussianMean().posterior, n_samples=50),
        fab.Waldo.from_moments(np.zeros_like, np.ones_like),
        pickle.loads(pickle.dumps(STATISTICS["log_posterior"])),
    ],
    ids=["constructed", "from_moments", "unpickled"],
)
def test_a_statistic_refuses_changes_once_constructed(statistic):
    # calibrators and their clones share a statistic, so a change would alter them all
    with pytest.raises(AttributeError, match="cannot be changed"):
        statistic.n_samples = 10
    with pytest.raises(AttributeError, match="cannot be changed"):
        del statistic.discrete
