import numpy as np
import pytest

from fabulous._arrays import as_observations, as_parameters, as_rng, chunks, torch_generator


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


def test_parameters_are_a_copy_so_the_input_is_never_modified():
    value = np.zeros((3, 1))
    array = as_parameters("theta", value)
    array += 1
    assert (value == 0).all()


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


def test_chunks_cover_every_index_once_in_order():
    pieces = list(chunks(10, 3))
    assert np.concatenate([np.arange(10)[s] for s in pieces]).tolist() == list(range(10))


@pytest.mark.parametrize(
    ("batch_size", "error"), [(0, ValueError), (2.5, TypeError), (True, TypeError)]
)
def test_invalid_batch_sizes_raise(batch_size, error):
    with pytest.raises(error, match="batch_size"):
        list(chunks(10, batch_size))


def test_a_generator_is_used_as_given_and_a_seed_is_reproducible():
    generator = np.random.default_rng(0)
    assert as_rng(generator) is generator
    assert as_rng(7).random() == as_rng(7).random()


@pytest.mark.parametrize("rng", [True, "0", 1.5])
def test_other_rng_values_raise_type_error(rng):
    with pytest.raises(TypeError, match="rng must be"):
        as_rng(rng)


def test_torch_generator_is_seeded_from_the_numpy_generator():
    torch = pytest.importorskip("torch")

    def draw(seed):
        return torch.rand(3, generator=torch_generator(np.random.default_rng(seed)))

    assert torch.equal(draw(0), draw(0))
    assert not torch.equal(draw(0), draw(1))
