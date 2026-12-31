import contextlib
import functools
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from scipy import stats

import fabulous as fab
from fabulous.adapters import SbiPosterior, SbiRatio
from fabulous.calibration.backends import NeuralMonotone, NeuralQuantile

D = torch.distributions
RNG = np.random.default_rng(0)
THETA = RNG.uniform(-3, 3, size=(300, 1))
X = THETA + RNG.standard_normal(THETA.shape)


@pytest.fixture(autouse=True)
def _validation(monkeypatch):
    # PyTorch's default, which an import of zuko, by sbi for one, turns off
    monkeypatch.setattr(D.Distribution, "_validate_args", True)


class _Network(torch.nn.Module):
    # a posterior network with the two layers whose output depends on the mode, one of them
    # kept in evaluation mode by the user, as a frozen layer is
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(0)
            self.normalized = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.BatchNorm1d(8))
            self.frozen = torch.nn.BatchNorm1d(8)
            self.output = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(8, 1))
        self.train()
        self.frozen.eval()

    def forward(self, x):
        mean = self.output(self.frozen(self.normalized(x)))
        return D.Independent(D.Normal(mean, 1.0), 1)

    def functional(self, x):
        mean = torch.nn.functional.dropout(self.frozen(x.expand(-1, 8)), 0.5, self.training)
        return D.Independent(D.Normal(mean[:, :1], 1.0), 1)


def _modes(network):
    return [module.training for module in network.modules()]


def _tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


class _Protocol:
    # a user's own posterior, which holds its network in a dict
    def __init__(self, network):
        self.networks = {"posterior": network}

    def log_prob(self, theta, x):
        with torch.no_grad():
            return self.networks["posterior"](_tensor(x)).log_prob(_tensor(theta))


class _Classifier:
    # a user's own classifier with scikit-learn's interface
    classes_ = np.array([0, 1])

    def __init__(self, network):
        self.networks = {"classifier": network}

    def predict_proba(self, features):
        with torch.no_grad():
            logit = self.networks["classifier"](_tensor(features[:, 1:])).mean
        return torch.sigmoid(torch.hstack([-logit, logit])).numpy()


def _notebook(source, network):
    # what source defines in a notebook that has the network among its globals
    return eval(source, {"network": network, "__name__": "notebook"})


def _method(network):
    # an object of a notebook's class, whose method names the global network
    source = "lambda self, theta, x: network(x.float()).log_prob(theta.float()).detach()"
    log_prob = _notebook(source, network)
    tensors = {"log_prob": lambda self, theta, x: self.evaluate(*map(torch.tensor, (theta, x)))}
    return type("Posterior", (), {"evaluate": log_prob, **tensors})()


def _config(network):
    return types.SimpleNamespace(network=network)


def _configured(config, x):
    return config.network(x)


def _static(network):
    # a model whose static method refers to the network
    class Model:
        @staticmethod
        def mean(x):
            return network(x)

        def __call__(self, x):
            return self.mean(x)

    return Model()


def _sbi_posterior(network):
    # as sbi's DirectPosterior: it holds an estimator and puts it in evaluation mode itself
    def log_prob_batched(self, theta, x, norm_posterior=True):
        self.posterior_estimator.eval()
        return self.posterior_estimator(x).log_prob(theta[0])[None]

    methods = {
        "log_prob_batched": log_prob_batched,
        "potential": None,
        "sample": lambda self, shape, x: None,
        "sample_batched": lambda self, shape, x: None,
    }
    posterior = type("Posterior", (), {"__module__": "sbi.inference", **methods})()
    posterior.posterior_estimator = network
    return SbiPosterior(posterior)


def _sbi_ratio(network):
    network.unnormalized_log_ratio = lambda theta, x: network(x).log_prob(theta)
    return SbiRatio(network)


@pytest.mark.parametrize(
    "statistic",
    [
        fab.LogPosterior,
        lambda network: fab.LogPosterior(lambda x: network(x)),
        lambda network: fab.LogPosterior(lambda x, network=network: network(x)),
        lambda network: fab.LogPosterior(_notebook("lambda x: (lambda: network(x))()", network)),
        lambda network: fab.LogPosterior(_method(network)),
        lambda network: fab.LogPosterior(functools.partial(lambda n, x: n(x), network)),
        lambda network: fab.LogPosterior(network.functional),
        lambda network: fab.LogPosterior(torch.no_grad()(network.functional)),
        lambda network: fab.LogPosterior(functools.partial(_configured, _config(network))),
        lambda network: fab.LogPosterior(_static(network)),
        lambda network: fab.LogPosterior(_Protocol(network)),
        lambda network: fab.LogPosterior(_sbi_posterior(network)),
        lambda network: fab.ACORE(_sbi_ratio(network), reference=THETA[:3]),
        lambda network: fab.ACORE(_Classifier(network), reference=THETA[:3]),
        lambda network: fab.Statistic(_Protocol(network).log_prob),
        lambda network: fab.Waldo.from_moments(lambda x: network(_tensor(x)).mean.detach().numpy()),
        lambda network: fab.Waldo(network, n_samples=5),
    ],
    ids=[
        "module",
        "closure",
        "default argument",
        "global",
        "method that names a global",
        "partial",
        "bound method",
        "decorated by PyTorch",
        "namespace",
        "static method",
        "protocol",
        "sbi",
        "sbi ratio",
        "classifier",
        "function",
        "moments",
        "draws",
    ],
)
def test_a_network_left_in_training_mode_is_evaluated_in_evaluation_mode(statistic):
    # regression: batch normalization in training mode mixes the pairs of a batch, and sets
    # of nominal level 0.9 covered 0.45
    def values(network):
        built = statistic(network)
        return built.paired(THETA, X, rng=1), built.grid(THETA[:3], X, rng=1)

    expected = values(_Network().eval())
    network = _Network()
    before, state = _modes(network), {k: v.clone() for k, v in network.state_dict().items()}
    for value, wanted in zip(values(network), expected, strict=True):
        np.testing.assert_array_equal(value, wanted)
    assert _modes(network) == before
    for name, value in network.state_dict().items():
        assert torch.equal(value, state[name]), name


def test_the_modes_of_a_network_are_restored_when_its_evaluation_raises():
    network = _Network()
    before = _modes(network)
    for model in (network, lambda x: network(x)):
        with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
            fab.as_posterior(model).log_prob(THETA, np.hstack([X, X]))
        assert _modes(network) == before


def test_a_function_that_switches_the_mode_of_its_network_decides_it():
    network = _Network().eval()

    def model(x):
        network.train()
        try:
            return network(x)
        finally:
            network.eval()

    fab.as_posterior(model).log_prob(THETA, X)
    assert _modes(network) == [False] * len(_modes(network))


def test_a_compiled_network_runs_compiled_in_a_function():
    runs = []

    def backend(graph, inputs):
        def run(*args):
            runs.append(len(args))
            return graph(*args)

        return run

    def model(x):
        return D.Independent(D.Normal(compiled(x), 1.0), 1)

    network = _Network()
    layers = torch.nn.Sequential(network.normalized, network.output)
    compiled = torch.compile(layers, backend=backend, fullgraph=True)
    before = _modes(layers)
    values = fab.as_posterior(model).log_prob(THETA, X)
    assert runs
    assert _modes(layers) == before
    np.testing.assert_array_equal(
        values,
        fab.as_posterior(lambda x: D.Independent(D.Normal(layers(x), 1.0), 1)).log_prob(THETA, X),
    )


def test_a_network_shared_by_threads_stays_in_evaluation_mode_until_the_last_is_done():
    inside, finish = threading.Event(), threading.Event()

    class Slow(_Network):
        def forward(self, x):
            if len(x) == len(X):  # the evaluation in the other thread
                inside.set()
                finish.wait(10)
            return super().forward(x)

    network = Slow()
    before = _modes(network)
    posterior = fab.as_posterior(network)
    with ThreadPoolExecutor(1) as executor:
        slow = executor.submit(posterior.log_prob, THETA, X)
        assert inside.wait(10)
        posterior.log_prob(THETA[:5], X[:5])
        finish.set()
        values = slow.result()
    np.testing.assert_array_equal(values, fab.as_posterior(_Network().eval()).log_prob(THETA, X))
    assert _modes(network) == before


POINTS = np.array([[-0.5], [0.25], [0.75], [1.5]])


@pytest.mark.parametrize(
    ("prior", "reference"),
    [
        (D.Uniform(0.0, 1.0), stats.uniform()),
        (D.Independent(D.Uniform(torch.zeros(1), torch.ones(1)), 1), stats.uniform()),
        (D.LogNormal(0.0, 1.0), stats.lognorm(1)),
        # without its validation PyTorch gives NaN, and Exponential a finite density
        (D.LogNormal(0.0, 1.0, validate_args=False), stats.lognorm(1)),
        (D.Exponential(1.0, validate_args=False), stats.expon()),
        (D.Beta(2.0, 2.0), stats.beta(2, 2)),
        (
            D.TransformedDistribution(
                D.MixtureSameFamily(D.Categorical(torch.ones(2)), D.Normal(torch.zeros(2), 1.0)),
                D.ExpTransform(),
            ),
            stats.lognorm(1),
        ),
        # PyTorch declares this one's support as the whole line
        (
            D.TransformedDistribution(D.Uniform(0.0, 1.0), D.AffineTransform(0.5, 2.0)),
            stats.uniform(0.5, 2),
        ),
    ],
)
def test_a_pytorch_prior_excludes_the_parameters_outside_its_support(prior, reference):
    # regression: PyTorch raises there, where λ = +∞ is documented
    posterior = fab.examples.GaussianMean().posterior
    statistic = fab.PosteriorRatio(posterior, prior)
    expected = fab.PosteriorRatio(posterior, reference).grid(POINTS, [[0.0]])
    assert np.isposinf(expected[0, 0])
    np.testing.assert_allclose(statistic.grid(POINTS, [[0.0]]), expected, rtol=1e-6)
    everywhere_outside = statistic.paired([[-0.5]], [[0.0]])
    np.testing.assert_array_equal(everywhere_outside, [np.inf])


@pytest.mark.parametrize(
    ("model", "logpdf"),
    [
        (lambda x: D.Independent(D.LogNormal(x, 1.0), 1), stats.lognorm(1).logpdf),
        (lambda x: D.Independent(D.Uniform(x, x + 1.0), 1), stats.uniform().logpdf),
        (lambda x: D.Independent(D.Beta(2.0 + x, 2.0), 1), stats.beta(2, 2).logpdf),
        # the components have different supports, (0, 0.5) and (0.5, 1)
        (
            lambda x: D.MixtureSameFamily(
                D.Categorical(torch.ones(len(x), 2)),
                D.Independent(
                    D.Uniform(
                        torch.tensor([[0.0], [0.5]]).expand(len(x), 2, 1),
                        torch.tensor([[0.5], [1.0]]).expand(len(x), 2, 1),
                    ),
                    1,
                ),
            ),
            stats.uniform().logpdf,
        ),
    ],
    ids=["LogNormal", "Uniform", "Beta", "mixture"],
)
def test_a_pytorch_posterior_excludes_the_parameters_outside_its_support(model, logpdf):
    values = fab.LogPosterior(model).grid(POINTS, [[0.0], [0.0]])
    expected = np.tile(-logpdf(POINTS[:, 0]), (2, 1))
    assert np.isposinf(expected[0, 0])
    np.testing.assert_allclose(values, expected, rtol=1e-6, atol=1e-7)


def test_the_exclusion_outside_the_support_hides_no_other_error():
    nan = torch.tensor([float("nan")])
    # every comparison with a NaN bound is false, so each θ would look outside the support
    broken = D.Independent(D.Uniform(nan, torch.ones(1), validate_args=False), 1)
    posterior = fab.examples.GaussianMean().posterior
    with pytest.raises(ValueError, match="NaN"):
        fab.PosteriorRatio(posterior, broken).grid(POINTS, [[0.0]])

    class NaNInverse(D.AffineTransform):  # its log determinant is finite
        def _inverse(self, y):
            return y * nan

    flow = D.TransformedDistribution(D.Uniform(0.0, 1.0), NaNInverse(0.0, 1.0))
    with pytest.raises(ValueError, match="NaN"):
        fab.PosteriorRatio(posterior, flow).paired([[0.5]], [[0.0]])
    three = D.Dirichlet(torch.ones(3))
    with pytest.raises(ValueError, match="must match event_shape"):
        fab.PosteriorRatio(posterior, three).paired(POINTS, np.zeros((4, 1)))


def test_one_column_of_theta_is_not_broadcast_over_the_parameters_of_a_distribution():
    def three(x):
        return D.Independent(D.Normal(x.expand(-1, 3), 1.0), 1)

    with pytest.raises(ValueError, match=r"event_shape of the distribution, \(3,\), got .*4, 1"):
        fab.LogPosterior(three).paired(POINTS, np.zeros((4, 1)))
    prior = three(torch.zeros(1, 1)).expand((1,))
    with pytest.raises(ValueError, match="event_shape"):
        fab.PosteriorRatio(fab.examples.GaussianMean().posterior, prior).paired(POINTS, POINTS)


@pytest.mark.parametrize("inverse", [False, True])
def test_the_points_that_a_transform_caches_do_not_change_the_density(inverse):
    transform = D.ExpTransform(cache_size=1)
    base, used, reference = D.Normal(0.0, 1.0, validate_args=False), transform, stats.lognorm(1)
    if inverse:
        base, used, reference = (
            D.LogNormal(0.0, 1.0, validate_args=False),
            transform.inv,
            stats.norm(),
        )
    prior = D.TransformedDistribution(base, used, validate_args=False)
    prior.log_prob(torch.tensor(float("nan")))
    cached = transform._cached_x_y
    posterior = fab.examples.GaussianMean().posterior
    expected = fab.PosteriorRatio(posterior, reference).grid(POINTS, [[0.0]])
    statistic = fab.PosteriorRatio(posterior, prior)
    for _ in range(2):
        np.testing.assert_allclose(statistic.grid(POINTS, [[0.0]]), expected, rtol=1e-6)
    assert transform._cached_x_y is cached


def test_the_transform_of_a_prior_calls_its_network_in_evaluation_mode():
    class Dropped(D.AffineTransform):
        def __init__(self):
            super().__init__(0.0, 1.0)
            self.network = torch.nn.Dropout(0.5)

        def _inverse(self, y):
            return self.network(y)

    transform = Dropped()
    posterior = fab.examples.GaussianMean().posterior
    prior = D.TransformedDistribution(D.Normal(0.0, 1.0), transform)
    np.testing.assert_allclose(
        fab.PosteriorRatio(posterior, prior).paired(THETA, X),
        fab.PosteriorRatio(posterior, stats.norm()).paired(THETA, X),
        rtol=1e-6,
        atol=1e-7,
    )
    assert transform.network.training


def test_a_distribution_of_undeclared_support_decides_its_own_density():
    class Undeclared(D.Distribution):
        def log_prob(self, value):
            if (value < 0).any():
                raise ValueError("negative")
            return -value

    prior = Undeclared(validate_args=False)
    statistic = fab.PosteriorRatio(fab.examples.GaussianMean().posterior, prior)
    assert np.isfinite(statistic.paired(POINTS[1:], np.zeros((3, 1)))).all()
    with pytest.raises(ValueError, match="negative"):
        statistic.paired(POINTS, np.zeros((4, 1)))


T = np.abs(X - THETA)[:, 0]
CUTOFFS = np.column_stack([RNG.permutation(T), THETA])


def _quantile():
    return NeuralQuantile(0.9, epochs=3, folds=2, random_state=0).fit(THETA, T).predict(THETA)


def _monotone():
    model = NeuralMonotone(epochs=3, batch_size=64, random_state=0)
    return model.fit(CUTOFFS, T >= CUTOFFS[:, 0]).predict_proba(CUTOFFS)


@contextlib.contextmanager
def _default_dtype(dtype):
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


@pytest.mark.parametrize("evaluate", [_quantile, _monotone])
@pytest.mark.parametrize(
    "context",
    [
        torch.no_grad,
        torch.inference_mode,
        lambda: torch.device("meta"),  # stands for a default device other than the CPU
        lambda: _default_dtype(torch.float64),
    ],
    ids=["no_grad", "inference_mode", "default device", "default dtype"],
)
def test_a_default_network_is_the_same_in_every_context_of_the_caller(evaluate, context):
    def settings():
        return (
            torch.is_grad_enabled(),
            torch.is_inference_mode_enabled(),
            torch.empty(0).device,
            torch.get_default_dtype(),
        )

    expected = evaluate()
    with context():
        before = settings()
        values = evaluate()
        assert settings() == before
    np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize("evaluate", [_quantile, _monotone])
def test_default_networks_fitted_in_threads_equal_those_fitted_in_sequence(evaluate):
    # regression: the fits drew from PyTorch's global state, which threads share
    expected = evaluate()
    state = torch.random.get_rng_state()
    with ThreadPoolExecutor(4) as executor:
        fits = list(executor.map(lambda _: evaluate(), range(8)))
    for values in fits:
        np.testing.assert_array_equal(values, expected)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_posterior_draws_in_threads_equal_those_in_sequence():
    def model(x):
        time.sleep(1e-3)  # lets another thread in between the seed and the draws
        return D.Independent(D.Normal(x, 1.0), 1)

    statistic = fab.Waldo(model, n_samples=20)
    expected = [statistic.paired(THETA, X, rng=seed) for seed in range(16)]
    state = torch.random.get_rng_state()
    with ThreadPoolExecutor(4) as executor:
        draws = list(executor.map(lambda seed: statistic.paired(THETA, X, rng=seed), range(16)))
    np.testing.assert_array_equal(draws, expected)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_an_sbi_posterior_without_batched_methods_is_evaluated_by_one_thread_at_a_time():
    # such a posterior keeps the observation of its last call
    def potential(self, theta, x):
        self.x = x
        time.sleep(1e-3)
        return -((theta - self.x) ** 2).sum(-1)

    methods = {
        "potential": potential,
        "sample": lambda self, shape, x: None,
        "sample_batched": lambda self, shape, x: None,
    }
    posterior = SbiPosterior(type("MCMC", (), {"__module__": "sbi.inference", **methods})())
    observations = np.arange(16.0)[:, None, None]
    with ThreadPoolExecutor(4) as executor:
        values = list(executor.map(lambda x: posterior.log_prob([[0.0]], x), observations))
    np.testing.assert_array_equal(np.ravel(values), -(np.arange(16.0) ** 2))


@pytest.mark.parametrize("n", [1, 5])
def test_arrays_with_negative_strides_give_the_values_of_their_copies(n):
    # regression: PyTorch refuses them, on an axis of length 1 as well
    theta, x = THETA[:n][::-1], np.hstack([X, X])[:n][::-1, ::-1]
    posterior = fab.as_posterior(lambda x: D.Independent(D.Normal(x[:, :1], 1.0), 1))
    np.testing.assert_array_equal(
        posterior.log_prob(theta, x), posterior.log_prob(theta.copy(), x.copy())
    )
    np.testing.assert_array_equal(
        posterior.sample(3, x, rng=0), posterior.sample(3, x.copy(), rng=0)
    )
    fit = NeuralQuantile(epochs=1, random_state=0).fit(theta, T[:n][::-1])
    copied = NeuralQuantile(epochs=1, random_state=0).fit(theta.copy(), T[:n][::-1].copy())
    np.testing.assert_array_equal(fit.predict(theta), copied.predict(theta))
