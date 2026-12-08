import warnings

import numpy as np
import pytest
import torch
from scipy import special, stats

import fabulous as fab
from fabulous._arrays import torch_seeded
from fabulous.adapters import ClassifierRatio, DistributionPosterior, SbiPosterior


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
        (estimator, r"trainer\.build_posterior\(model\)"),
    ]:
        with pytest.raises(TypeError, match=call):
            fab.as_posterior(model)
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
        (estimator, r"trainer\.build_posterior\(model\)"),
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
