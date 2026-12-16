import numpy as np
import pytest

from mnn import Tensor


@pytest.fixture
def matrix() -> np.ndarray:
    return np.array([[1.1, 1.2, 1.3], [3.3, 3.2, 3.1]])


@pytest.mark.parametrize(
    ("data", "expected_shape"),
    [
        ([1, 2, 3], (3,)),
        ([[0.5, 1.5], [2.5, 3.5]], (2, 2)),
        (np.array([[0.5, 1.5], [2.5, 3.5]]), (2, 2)),
        (5, ()),
    ],
)
def test_shape_type(data: object, expected_shape: tuple[int, ...]) -> None:
    tensor = Tensor(data)
    assert tensor.shape == expected_shape
    assert tensor.data.dtype == np.float64


def test_init_grad(matrix: np.ndarray) -> None:
    tensor = Tensor(matrix)
    assert tensor.grad.shape == tensor.data.shape
    np.testing.assert_array_equal(tensor.grad, np.zeros((2, 3)))


def test_zero_grad_inplace(matrix: np.ndarray) -> None:
    tensor = Tensor(matrix)
    tensor.grad[...] = 2.5
    grad_before = tensor.grad
    tensor.zero_grad()
    np.testing.assert_array_equal(tensor.grad, np.zeros((2, 3)))
    assert tensor.grad is grad_before


def test_defensive_copy(matrix: np.ndarray) -> None:
    tensor = Tensor(matrix)
    matrix[0][0] = 5.9
    assert tensor.data[0][0] == 1.1
    assert tensor.data is not matrix


def test_repr(matrix: np.ndarray) -> None:
    assert repr(Tensor(matrix)) == "Tensor(shape=(2, 3))"
