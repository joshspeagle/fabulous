import numpy as np
import pytest

from fabulous._arrays import (
    as_parameters,
    as_rng,
    from_package,
    positive_int,
    row_keys,
    torch_seeded,
)


@pytest.mark.parametrize(
    ("value", "shape"), [(2.0, (1, 1)), ([1.0, 2.0, 3.0], (3, 1)), ([[1, 2]], (1, 2))]
)
def test_parameters_are_promoted_to_two_dimensional_float64(value, shape):
    array = as_parameters("theta", value)
    assert array.shape == shape
    assert array.dtype == np.float64


@pytest.mark.parametrize("value", [np.zeros((2, 2, 2)), np.zeros((0, 2)), np.zeros((2, 0))])
def test_parameters_of_the_wrong_shape_raise_naming_the_argument(value):
    with pytest.raises(ValueError, match="theta must have shape"):
        as_parameters("theta", value)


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


def test_torch_subclasses_from_other_packages_are_recognized():
    torch = pytest.importorskip("torch")
    # sbi's BoxUniform is a torch.distributions.Independent defined in sbi.utils
    box = type("BoxUniform", (torch.distributions.Independent,), {"__module__": "sbi.utils"})
    prior = box(torch.distributions.Uniform(torch.zeros(2), torch.ones(2)), 1)
    assert from_package(prior, "torch")
    assert not from_package(np.zeros(2), "torch")


def test_a_generator_is_used_as_given():
    generator = np.random.default_rng(0)
    assert as_rng(generator) is generator


@pytest.mark.parametrize(("rng", "error"), [(True, TypeError), ("0", TypeError), (-1, ValueError)])
def test_other_rng_values_raise_naming_the_argument(rng, error):
    with pytest.raises(error, match="rng must be"):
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


def test_row_keys_match_equal_rows_including_signed_zeros_and_no_others():
    rows = np.array([[0.0, 1.0], [-0.0, 1.0], [1.0, 0.0], [0.0, 1.0 + 1e-15]])
    np.testing.assert_array_equal(np.isin(row_keys(rows), row_keys(rows[:1])), [1, 1, 0, 0])
