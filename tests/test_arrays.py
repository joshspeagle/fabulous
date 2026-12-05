import numpy as np
import pytest

from fabulous._arrays import as_observations, as_parameters, as_rng, positive_int, torch_seeded


@pytest.mark.parametrize(
    ("value", "dim", "shape"),
    [
        (2.0, None, (1, 1)),
        ([1.0, 2.0, 3.0], None, (3, 1)),
        ([1, 2], 1, (2, 1)),
        ([[1, 2]], 2, (1, 2)),
    ],
)
def test_parameters_are_promoted_to_two_dimensional_float64(value, dim, shape):
    array = as_parameters("theta", value, dim=dim)
    assert array.shape == shape
    assert array.dtype == np.float64


@pytest.mark.parametrize(
    ("value", "dim"),
    [([1.0, 2.0], 2), (np.zeros((2, 3)), 2), (np.zeros((2, 2, 2)), None), (np.zeros((0, 2)), None)],
)
def test_parameters_of_the_wrong_shape_raise_naming_the_argument(value, dim):
    with pytest.raises(ValueError, match="theta must have shape"):
        as_parameters("theta", value, dim=dim)


def test_nonfinite_parameters_raise_with_the_offending_rows():
    with pytest.raises(ValueError, match=r"theta must be finite; rows \[1\]"):
        as_parameters("theta", [[0.0, 1.0], [np.nan, 1.0]])


def test_nonnumeric_parameters_raise_type_error_naming_the_argument():
    with pytest.raises(TypeError, match="theta must be an array of numbers"):
        as_parameters("theta", ["a", "b"])


def test_tensor_parameters_give_the_same_float64_array_as_numpy():
    torch = pytest.importorskip("torch")
    value = np.random.default_rng(0).normal(size=(4, 2)).astype(np.float32)
    from_tensor = as_parameters("theta", torch.from_numpy(value))
    assert from_tensor.dtype == np.float64
    np.testing.assert_array_equal(from_tensor, as_parameters("theta", value))


def test_tensor_observations_are_passed_through_unconverted():
    torch = pytest.importorskip("torch")
    x = torch.zeros(3, 2)
    assert as_observations("x", x) is x


def test_observations_without_a_leading_axis_raise():
    with pytest.raises(ValueError, match="keep the leading axis"):
        as_observations("x", 1.0)


def test_a_generator_is_used_as_given():
    generator = np.random.default_rng(0)
    assert as_rng(generator) is generator


@pytest.mark.parametrize("rng", [True, "0", 1.5])
def test_other_rng_values_raise_type_error(rng):
    with pytest.raises(TypeError, match="rng must be"):
        as_rng(rng)


@pytest.mark.parametrize(("value", "error"), [(0, ValueError), (2.5, TypeError), (True, TypeError)])
def test_counts_must_be_positive_integers(value, error):
    with pytest.raises(error, match="batch_size must be a positive integer"):
        positive_int("batch_size", value)


def test_torch_draws_are_seeded_from_rng_and_leave_the_torch_state_alone():
    torch = pytest.importorskip("torch")
    state = torch.random.get_rng_state()

    def draw(seed):
        with torch_seeded(np.random.default_rng(seed)):
            return torch.rand(3)

    assert torch.equal(draw(0), draw(0))
    assert not torch.equal(draw(0), draw(1))
    assert torch.equal(state, torch.random.get_rng_state())
