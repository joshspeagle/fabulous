import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import special, stats

import fabulous as fab
from fabulous._torch import torch_seeded
from fabulous.adapters import (
    ClassifierRatio,
    DistributionPosterior,
    SbiLikelihood,
    SbiPosterior,
)


class _Classifier:
    # a fitted classifier whose probability of class 1 is given; classes_ in the order
    # [1, 0], so that taking column 1 of predict_proba would be the wrong class
    classes_ = np.array([1, 0])

    def __init__(self, probability):
        self.probability = np.asarray(probability, dtype=float)

    def predict_proba(self, features):
        self.features = features
        p = self.probability[: len(features)]
        return np.column_stack([p, 1 - p])


@pytest.mark.parametrize(
    ("adapt", "accepted"),
    [
        (fab.as_posterior, "an sbi posterior, an object with log_prob"),
        (fab.as_ratio, "an sbi ratio"),
    ],
)
def test_an_unknown_model_raises_listing_the_accepted_kinds(adapt, accepted):
    with pytest.raises(TypeError, match=accepted):
        adapt(3.0)


def test_a_classifier_ratio_is_the_log_odds_of_class_one_on_stacked_features():
    probability = np.array([0.2, 0.5, 0.9])
    classifier = _Classifier(probability)
    ratio = fab.as_ratio(classifier)
    assert isinstance(ratio, ClassifierRatio)
    theta = np.array([[0.0], [1.0], [2.0]])
    x = np.arange(12.0).reshape(3, 2, 2)
    np.testing.assert_allclose(ratio.log_ratio(theta, x), special.logit(probability), rtol=1e-12)
    np.testing.assert_array_equal(classifier.features, np.hstack([theta, x.reshape(3, 4)]))


def test_a_classifier_ratio_warns_when_clipping_exceeds_one_percent_of_pairs():
    # 1 clipped pair in 100 is at the threshold and does not warn; 2 in 100 do
    theta, x = np.zeros((100, 1)), np.zeros((100, 1))
    at_threshold = ClassifierRatio(_Classifier([1.0] + [0.5] * 99))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = at_threshold.log_ratio(theta, x)
    assert np.isfinite(values).all()
    assert values[0] == pytest.approx(special.logit(1 - 1e-12))
    past_threshold = ClassifierRatio(_Classifier([1.0, 0.0] + [0.5] * 98))
    with pytest.warns(fab.CalibrationWarning, match="2.0% of pairs"):
        past_threshold.log_ratio(theta, x)


def test_a_classifier_ratio_raises_on_a_nan_probability_naming_the_pair():
    ratio = ClassifierRatio(_Classifier([0.5, np.nan, 0.5]))
    with pytest.raises(ValueError, match=r"NaN at pairs \[1\]"):
        ratio.log_ratio(np.zeros((3, 1)), np.zeros((3, 1)))


def test_a_classifier_without_the_classes_zero_and_one_raises():
    classifier = _Classifier([0.5])
    classifier.classes_ = np.array([0, 2])
    with pytest.raises(ValueError, match="classes 0 and 1"):
        ClassifierRatio(classifier)


def test_a_classifier_ratio_raises_when_theta_and_x_have_different_lengths():
    with pytest.raises(ValueError, match="same number of rows, got 2 and 3"):
        ClassifierRatio(_Classifier([0.5] * 3)).log_ratio(np.zeros((2, 1)), np.zeros((3, 1)))


def test_a_classifier_fitted_on_another_number_of_features_raises_before_predicting():
    classifier = _Classifier([0.5] * 2)
    classifier.n_features_in_ = 3
    with pytest.raises(ValueError, match=r"fitted on 3 features, but theta and x give 1 \+ 4"):
        ClassifierRatio(classifier).log_ratio(np.zeros((2, 1)), np.zeros((2, 2, 2)))


def _gaussian():
    # the posterior N(x, 0.5²) of a one-dimensional parameter
    def model(x):
        return torch.distributions.Independent(torch.distributions.Normal(x, 0.5), 1)

    return model


def test_a_distribution_posterior_evaluates_the_distribution_of_each_observation():
    posterior = fab.as_posterior(_gaussian())
    assert isinstance(posterior, DistributionPosterior)
    theta, x = np.array([[0.0], [1.0], [3.0]]), np.array([[0.0], [0.0], [2.0]])
    expected = stats.norm(x[:, 0], 0.5).logpdf(theta[:, 0])
    # float32, PyTorch's default dtype: relative error about 1e-7
    np.testing.assert_allclose(posterior.log_prob(theta, x), expected, rtol=1e-6)
    from_tensor = posterior.log_prob(theta, torch.tensor(x, dtype=torch.float32))
    np.testing.assert_array_equal(from_tensor, posterior.log_prob(theta, x))


def test_distribution_posterior_draws_have_shape_m_n_p_and_follow_the_seed():
    posterior = DistributionPosterior(_gaussian())
    x = np.array([[0.0], [100.0]])
    draws = posterior.sample(50, x, rng=0)
    assert draws.shape == (2, 50, 1)
    # the mean of 50 draws at sd 0.5 has standard error 0.5/√50 ≈ 0.07; five of them
    # tell the second observation's draws from the first's, 100 away
    assert abs(draws[1].mean() - 100.0) < 5 * 0.5 / np.sqrt(50)
    np.testing.assert_array_equal(draws, posterior.sample(50, x, rng=0))
    assert not np.array_equal(draws, posterior.sample(50, x, rng=1))


def test_a_distribution_of_independent_coordinates_is_told_to_make_them_one_event():
    posterior = DistributionPosterior(lambda x: torch.distributions.Normal(x, 1.0))
    with pytest.raises(ValueError, match=r"got \(3, 1\); .*distributions\.Independent"):
        posterior.log_prob(np.zeros((3, 1)), np.zeros((3, 1)))
    # a batch over observations broadcasts to (n, n), which Independent would sum over
    broadcast = DistributionPosterior(lambda x: torch.distributions.Normal(x[:, 0], 1.0))
    with pytest.raises(ValueError, match=r"got \(3, 3\)$"):
        broadcast.log_prob(np.zeros((3, 1)), np.zeros((3, 1)))


def _flow_matching_network():
    from sbi.inference import FMPE

    with torch_seeded(np.random.default_rng(0)), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sbi warns that one epoch does not converge
        trainer = FMPE(show_progress_bars=False)
        pairs = torch.randn(100, 1), torch.randn(100, 1)
        return trainer.append_simulations(*pairs).train(max_num_epochs=1)


def test_a_model_passed_in_place_of_a_posterior_is_told_the_call_that_makes_one(sbi_models):
    from sklearn.linear_model import LogisticRegression

    _, ratio, trainer, estimator = sbi_models
    classifier = LogisticRegression().fit(np.eye(2), [0, 1])
    acore = r"fab\.ACORE\(model, reference=\.\.\.\)"
    build = r"trainer\.build_posterior\(\)"
    for model, call in [
        (classifier, acore),
        (ratio, acore),
        (_Ratio(), acore),
        (trainer, build),
        (estimator, r"trainer\.build_posterior\(model\).*fab\.adapters\.SbiLikelihood\(model\)"),
    ]:
        with pytest.raises(TypeError, match=call):
            fab.as_posterior(model)
    # a flow-matching network has no log_prob of its own
    with pytest.raises(TypeError, match=r"trainer\.build_posterior\(model\)$"):
        fab.as_posterior(_flow_matching_network())
    for model, call in [(classifier, acore), (trainer, build)]:
        with pytest.raises(TypeError, match=call):
            fab.Calibrator(model).fit(np.zeros((40, 1)), np.zeros((40, 1)))


def test_a_model_passed_in_place_of_a_ratio_is_told_the_call_that_makes_one(sbi_models):
    posterior, _, trainer, estimator = sbi_models
    log_posterior = r"fab\.LogPosterior\(model\)"
    for model, call in [
        (posterior, log_posterior),
        (torch.distributions.Normal(0.0, 1.0), r"got Normal$"),
        (trainer, r"trainer\.train\(\)"),
        # θ and x are both of shape (1,), so the network could be of either density
        (estimator, r"same shape.*build_posterior\(model\).*fab\.adapters\.SbiLikelihood\(model\)"),
    ]:
        with pytest.raises(TypeError, match=call):
            fab.ACORE(model, reference=np.zeros((2, 1)))


class _Ratio:
    def log_ratio(self, theta, x):
        return -0.5 * ((x - theta) ** 2).sum(axis=1)


def test_a_model_output_of_the_wrong_shape_raises():

    def unbatched(x):
        return torch.distributions.Normal(torch.zeros(()), 1.0)

    posterior = DistributionPosterior(unbatched)
    with pytest.raises(ValueError, match=r"log_prob must have shape \(3,\)"):
        posterior.log_prob(np.zeros((3, 1)), np.zeros((3, 1)))
    with pytest.raises(ValueError, match=r"draws must have shape \(5, 3, p\)"):
        posterior.sample(5, np.zeros((3, 1)))


def _fake_sbi_posterior():
    # an sbi-like posterior whose batched methods raise NotImplementedError, as for
    # FilteredDirectPosterior and RejectionPosterior: its potential and sample take a
    # single observation
    def log_prob_batched(self, theta, x, norm_posterior=True):
        raise NotImplementedError

    def potential(self, theta, x):
        assert x.shape[0] == 1
        self.calls += 1
        return -0.5 * ((theta - x) ** 2).sum(-1)

    def sample(self, sample_shape, x, show_progress_bars=True):
        assert not show_progress_bars
        return x + torch.randn(*sample_shape, x.shape[-1])

    def sample_batched(self, sample_shape, x, **kwargs):
        raise NotImplementedError

    methods = {
        "log_prob_batched": log_prob_batched,
        "potential": potential,
        "sample": sample,
        "sample_batched": sample_batched,
    }
    posterior = type("RejectionPosterior", (), {"__module__": "sbi.inference", **methods})()
    posterior.calls = 0
    return posterior


def test_an_sbi_posterior_without_batched_methods_uses_its_potential_per_observation():
    fake = _fake_sbi_posterior()
    posterior = fab.as_posterior(fake)
    assert isinstance(posterior, SbiPosterior)
    theta = np.array([[0.0], [1.0], [2.0], [3.0]])
    x = np.array([[1.0], [0.0], [1.0], [0.0]])
    np.testing.assert_allclose(posterior.log_prob(theta, x), -0.5 * (theta - x)[:, 0] ** 2)
    assert fake.calls == 2  # once per distinct observation
    draws = posterior.sample(3, x, rng=0)
    assert draws.shape == (4, 3, 1)
    np.testing.assert_array_equal(draws, posterior.sample(3, x, rng=0))


@pytest.mark.parametrize(
    "make",
    [
        lambda: torch.distributions.Normal(0.0, 1.0),
        lambda: type("ConditionalDensityEstimator", (), {"__module__": "sbi.neural_nets"})(),
    ],
    ids=["torch distribution", "sbi density estimator"],
)
def test_a_density_that_is_not_a_posterior_raises(make):
    with pytest.raises(TypeError, match="an sbi posterior"):
        fab.as_posterior(make())


def test_theta_takes_a_floating_dtype_when_x_holds_integer_counts():

    def model(x):
        return torch.distributions.Independent(torch.distributions.Normal(x.float(), 1.0), 1)

    values = DistributionPosterior(model).log_prob([[0.4], [0.9]], torch.tensor([[0], [0]]))
    # regression: θ was cast to the dtype of x, so 0.4 and 0.9 both became 0
    np.testing.assert_allclose(values, stats.norm.logpdf([0.4, 0.9]), rtol=1e-6)


def test_a_pytorch_posterior_takes_read_only_arrays_without_warning():
    theta, x = np.array([[0.0], [1.0]]), np.array([[0.0], [0.5]])
    theta.flags.writeable = x.flags.writeable = False
    posterior = fab.as_posterior(_gaussian())
    with warnings.catch_warnings():
        # regression: PyTorch warned that the array is not writable; it warns once per
        # process, so this test catches the bug only while no earlier test triggers it
        warnings.simplefilter("error")
        values = posterior.log_prob(theta, x)
    np.testing.assert_allclose(values, stats.norm(x[:, 0], 0.5).logpdf(theta[:, 0]), rtol=1e-6)


@pytest.fixture(scope="module")
def sbi_models():
    pytest.importorskip("sbi")
    from sbi.inference import NPE, NRE
    from sbi.utils import BoxUniform

    # a few epochs on GaussianMean(1): the adapters are checked against sbi's own
    # methods, which needs a trained network but not an accurate one
    rng = np.random.default_rng(0)
    theta = rng.normal(0.0, 2.0, size=(500, 1))
    x = fab.examples.GaussianMean().simulate(theta, rng=rng)
    theta_tensor, x_tensor = (torch.tensor(a, dtype=torch.float32) for a in (theta, x))
    prior = BoxUniform(torch.tensor([-8.0]), torch.tensor([8.0]))
    with torch_seeded(np.random.default_rng(0)), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sbi warns that a few epochs do not converge
        npe = NPE(prior, show_progress_bars=False)
        estimator = npe.append_simulations(theta_tensor, x_tensor).train(max_num_epochs=3)
        nre = NRE(prior, show_progress_bars=False)
        ratio = nre.append_simulations(theta_tensor, x_tensor).train(max_num_epochs=3)
    return npe.build_posterior(estimator), ratio, npe, estimator


def test_an_sbi_posterior_matches_its_unnormalized_log_prob_pair_by_pair(sbi_models):

    sbi_posterior, *_ = sbi_models
    posterior = fab.as_posterior(sbi_posterior)
    assert isinstance(posterior, SbiPosterior)
    theta = np.array([[0.0], [1.0], [9.0]])  # 9 is outside the prior: −∞
    x = np.array([[0.0], [0.5], [0.0]])
    expected = [
        float(
            sbi_posterior.log_prob(
                torch.tensor(t[None]), x=torch.tensor(o[None]), norm_posterior=False
            )
        )
        for t, o in zip(theta.astype(np.float32), x.astype(np.float32), strict=True)
    ]
    np.testing.assert_allclose(posterior.log_prob(theta, x), expected, rtol=1e-6)
    draws = posterior.sample(4, x, rng=1)
    assert draws.shape == (3, 4, 1)
    np.testing.assert_array_equal(draws, posterior.sample(4, x, rng=1))


def test_an_sbi_ratio_estimator_gives_its_unnormalized_log_ratio(sbi_models):

    _, estimator, *_ = sbi_models
    ratio = fab.as_ratio(estimator)
    theta, x = np.array([[0.0], [1.0]]), np.array([[0.0], [2.0]])
    with torch.no_grad():
        expected = estimator.unnormalized_log_ratio(
            torch.tensor(theta, dtype=torch.float32), torch.tensor(x, dtype=torch.float32)
        )
    np.testing.assert_array_equal(ratio.log_ratio(theta, x), expected.numpy().astype(np.float64))


def _nle(theta, x, **options):
    # sbi's NLE, trained on pairs with θ uniform on [−2, 2], and its network
    from sbi.inference import NLE
    from sbi.utils import BoxUniform

    prior = BoxUniform(torch.tensor([-2.0]), torch.tensor([2.0]))
    trainer = NLE(prior, show_progress_bars=False)
    pairs = [torch.tensor(a, dtype=torch.float32) for a in (theta, x)]
    return trainer, trainer.append_simulations(*pairs).train(**options)


@pytest.fixture(scope="module")
def nle():
    pytest.importorskip("sbi")
    # x of 3 draws of N(θ, 1); 3 epochs, since only the adapter is checked
    rng = np.random.default_rng(0)
    theta = rng.uniform(-2, 2, size=(500, 1))
    x = theta + rng.standard_normal((500, 3))
    with torch_seeded(np.random.default_rng(0)), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sbi warns that a few epochs do not converge
        return _nle(theta, x, max_num_epochs=3)


def test_an_sbi_likelihood_network_gives_its_log_density_summed_over_draws(nle):
    _, network = nle
    likelihood = fab.as_ratio(network)
    assert isinstance(likelihood, SbiLikelihood)
    rng = np.random.default_rng(1)
    theta, x = rng.uniform(-2, 2, (4, 1)), rng.standard_normal((4, 5, 3))
    expected = np.empty((4, 5))
    with torch.no_grad():
        for i, j in np.ndindex(4, 5):  # one pair and one draw per call
            draw = torch.tensor(x[i, j], dtype=torch.float32)
            at = torch.tensor(theta[i], dtype=torch.float32)
            expected[i, j] = float(network.log_prob(draw[None, None], condition=at[None]))
    # float32: a relative error of about 1e-7 in each of the flow's layers
    np.testing.assert_allclose(likelihood.log_ratio(theta, x[:, 0]), expected[:, 0], rtol=1e-5)
    np.testing.assert_allclose(likelihood.log_ratio(theta, x), expected.sum(axis=1), rtol=1e-5)
    from_tensor = likelihood.log_ratio(theta, torch.tensor(x, dtype=torch.float32))
    np.testing.assert_array_equal(from_tensor, likelihood.log_ratio(theta, x))


@pytest.mark.parametrize(
    ("theta_shape", "x_shape", "hint"),
    [
        ((3, 1), (3, 10), False),  # ten draws of one feature, for a network of three
        ((3, 1), (3, 3, 10), False),  # the draws on the last axis
        ((3, 1), (3, 2, 2, 3), False),
        ((3, 2), (3, 3), False),
        ((3, 3), (3, 1), True),  # a posterior network's shapes
    ],
)
def test_a_likelihood_network_refuses_other_shapes(nle, theta_shape, x_shape, hint):
    with pytest.raises(ValueError, match=r"x of shape \(n, 3\), or \(n, T, 3\)") as error:
        SbiLikelihood(nle[1]).log_ratio(np.zeros(theta_shape), np.zeros(x_shape))
    assert ("a network of p(θ ∣ x)" in str(error.value)) is hint


def test_an_sbi_likelihood_refuses_what_is_no_likelihood_network(sbi_models):
    posterior, _, _, estimator = sbi_models
    SbiLikelihood(estimator)  # θ and x of one shape: the user says which it is
    with pytest.raises(TypeError, match="got DirectPosterior"):
        SbiLikelihood(posterior)
    # a network of p(θ ∣ x) with images x
    image = SimpleNamespace(log_prob=None, input_shape=(1,), condition_shape=(8, 8))
    with pytest.raises(ValueError, match=r"theta of shape \(n, 8, 8\) .*a network of p\(θ ∣ x\)"):
        SbiLikelihood(image).log_ratio(np.zeros((3, 1)), np.zeros((3, 8, 8)))


def _calibration_warnings(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return [
        warning
        for warning in caught
        if issubclass(warning.category, fab.CalibrationWarning)
        and "leaves out p(x)" in str(warning.message)
    ]


def test_a_log_posterior_warns_of_a_posterior_from_a_likelihood_network(nle, sbi_models):
    from sbi.inference import EnsemblePosterior

    trainer, _ = nle
    likelihood_based = [
        trainer.build_posterior(sample_with="mcmc"),
        trainer.build_posterior(sample_with="rejection"),
        trainer.build_posterior(sample_with="vi"),
        EnsemblePosterior([trainer.build_posterior(), trainer.build_posterior()]),
    ]
    rng = np.random.default_rng(0)
    theta = rng.uniform(-2, 2, (300, 1))
    x = theta + rng.standard_normal((300, 3))
    grid = np.linspace(-2, 2, 5)[:, None]
    for posterior in likelihood_based:
        (warning,) = _calibration_warnings(lambda p=posterior: fab.LogPosterior(p))
        assert "fab.adapters.SbiLikelihood(network)" in str(warning.message)
        assert warning.filename == __file__
        # draws do not depend on the factor
        assert not _calibration_warnings(lambda p=posterior: fab.Waldo(p))
    posterior = likelihood_based[0]
    calibrator = fab.Calibrator(posterior, method="marginal_conformal")
    assert len(_calibration_warnings(lambda: calibrator.fit(theta, x))) == 1
    # an HPD region is normalized on its grid
    assert not _calibration_warnings(
        lambda: fab.hpd_indicators(posterior, theta[:2], x[:2], grid, 0.9)
    )
    npe = sbi_models[2]
    neural = [
        sbi_models[0],
        npe.build_posterior(sample_with="mcmc"),
        EnsemblePosterior([npe.build_posterior(), npe.build_posterior()]),
    ]
    for posterior in neural:
        assert not _calibration_warnings(lambda p=posterior: fab.LogPosterior(p))


@pytest.mark.slow
def test_a_likelihood_network_gives_sets_that_cover_and_are_as_long_as_the_posteriors():
    pytest.importorskip("sbi")
    # x holds 20 draws of N(θ, 1), and θ ~ U(−2, 2): the posterior is N(x̄, 1/20) truncated
    # to [−2, 2], where p(x) varies much from one x to the next
    d, sd = 20, 20**-0.5

    def simulate(n, rng):
        theta = rng.uniform(-2, 2, size=(n, 1))
        return theta, theta + rng.standard_normal((n, d))

    class Posterior:
        def log_prob(self, theta, x):
            mean = x.mean(axis=1)
            return stats.truncnorm.logpdf(theta[:, 0], (-2 - mean) / sd, (2 - mean) / sd, mean, sd)

    rng = np.random.default_rng(100)
    calibration, (theta, x) = simulate(10_000, rng), simulate(2_000, rng)
    grid = fab.Grid.regular([-2, 2], 401, support=[-2, 2])
    learner = fab.calibration.backends.boosting_quantile()

    def coverage_and_length(statistic):
        calibrator = fab.Calibrator(statistic, levels=0.9, estimator=learner, random_state=0)
        calibrator.fit(*calibration)
        volume = calibrator.confidence_sets(grid, x).volume
        return calibrator.contains(theta, x).mean(), volume.mean()

    _, exact = coverage_and_length(Posterior())
    reference = fab.Grid.regular([-2, 2], 81)
    results = []
    for seed in range(5):
        train = simulate(5_000, np.random.default_rng(seed))
        with torch_seeded(np.random.default_rng(seed)):
            _, network = _nle(*train)
        results.append(coverage_and_length(fab.BFF(network, reference=reference)))
    coverage, length = np.transpose(results)
    # The coverage of one seed has the binomial errors of 2,000 test pairs and of the
    # critical values from 10,000 calibration pairs, sd √(0.09/2000 + 0.09/10000) = 0.0073;
    # four of them
    np.testing.assert_allclose(coverage, 0.9, atol=0.03)
    # issue #205's criterion; the posterior built from the network gives 1.7 times the length
    np.testing.assert_allclose(length.mean(), exact, rtol=0.05)
