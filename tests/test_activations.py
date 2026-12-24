import numpy as np
import pytest
from helpers import numerical_grad

from mnn import Layer, ReLU, Sigmoid, Softmax


@pytest.fixture
def x() -> np.ndarray:
    return np.array([[1.0, 2.0, 3.0], [3.0, -2.0, -1.5]])


@pytest.fixture
def grad() -> np.ndarray:
    return np.array([[2.9, 3.6, -4.5], [0.0, 2.3, -1.5]])


@pytest.mark.parametrize("layer_cls", [ReLU, Sigmoid, Softmax])
def test_shape_unchange(layer_cls: type[Layer], x: np.ndarray, grad: np.ndarray) -> None:
    layer = layer_cls()
    assert x.shape == layer.forward(x).shape
    assert grad.shape == layer.backward(grad).shape


@pytest.mark.parametrize("layer_cls", [ReLU, Sigmoid, Softmax])
def test_no_parameters(layer_cls: type[Layer]) -> None:
    layer = layer_cls()
    assert layer.parameters() == []


@pytest.mark.parametrize("layer_cls", [ReLU, Sigmoid, Softmax])
def test_name(layer_cls: type[Layer]) -> None:
    layer = layer_cls()
    assert layer.name.startswith(type(layer).__name__.lower() + "_")


@pytest.mark.parametrize("layer_cls", [ReLU, Sigmoid, Softmax])
def test_backward_before_forward(layer_cls: type[Layer], grad: np.ndarray) -> None:
    layer = layer_cls()
    with pytest.raises(RuntimeError):
        layer.backward(grad)


@pytest.mark.parametrize("layer_cls", [ReLU, Sigmoid, Softmax])
def test_x_unchange(layer_cls: type[Layer], x: np.ndarray) -> None:
    x_copy = x.copy()
    layer = layer_cls()
    layer.forward(x)
    np.testing.assert_array_equal(x, x_copy)


@pytest.mark.parametrize("layer_cls", [ReLU, Sigmoid, Softmax])
def test_gradient_check_x(layer_cls: type[Layer], x: np.ndarray, grad: np.ndarray) -> None:
    def loss() -> float:
        return float((layer.forward(x) * grad).sum())

    layer = layer_cls()
    expected_grad = numerical_grad(loss, x)
    layer.forward(x)
    x_grad = layer.backward(grad)
    np.testing.assert_allclose(x_grad, expected_grad, rtol=1e-5, atol=1e-8)


def test_forward_relu() -> None:
    ins = np.array([[-2, 0, 3]])
    relu = ReLU()
    np.testing.assert_array_equal([[0, 0, 3]], relu.forward(ins))


@pytest.mark.parametrize(
    ("grad_in", "expected_grad_out"),
    [
        (np.ones((1, 3)), [[0, 0, 1]]),
        ([[5.0, 6.0, 7.0]], [[0.0, 0.0, 7.0]]),
    ],
)
def test_backward_and_mask_relu(grad_in: np.ndarray, expected_grad_out: np.ndarray) -> None:
    relu = ReLU()
    x = np.array([[-2.0, 0.0, 3.0]])
    relu.forward(x)
    np.testing.assert_array_equal(relu.backward(grad_in), expected_grad_out)


def test_forward_sigmoid() -> None:
    ins = np.array([[np.log(3), 0]])
    sigmoid = Sigmoid()
    np.testing.assert_allclose(sigmoid.forward(ins), [[0.75, 0.5]])


def test_symmetrical_sigmoid(x: np.ndarray) -> None:
    sigmoid = Sigmoid()
    np.testing.assert_allclose(1 - sigmoid.forward(x), sigmoid.forward(-x))


def test_backward_sigmoid() -> None:
    sigmoid = Sigmoid()
    sigmoid.forward(np.zeros((2, 3)))
    grad_out = sigmoid.backward(np.ones((2, 3)))
    np.testing.assert_allclose(grad_out, np.full((2, 3), 0.25))


def test_overflow_sigmoid() -> None:
    sigmoid = Sigmoid()
    with np.errstate(over="raise"):
        y = sigmoid.forward(np.array([[-1000.0, 1000.0]]))
    np.testing.assert_allclose(y, [[0.0, 1.0]])


def test_sigmoid_gradient_at_inf() -> None:
    sigmoid = Sigmoid()
    sigmoid.forward(np.array([[1000.0, -1000.0]]))
    grad_out = sigmoid.backward(np.ones((1, 2)))
    np.testing.assert_allclose(grad_out, [[0.0, 0.0]])
    assert not np.isnan(grad_out).any()


def test_softmax_sum_equal_one(x: np.ndarray) -> None:
    np.testing.assert_allclose(Softmax().forward(x).sum(axis=1), np.ones(2))


def test_forward_softmax() -> None:
    ins = np.array([[0, np.log(2)]])
    np.testing.assert_allclose(Softmax().forward(ins), [[1 / 3, 2 / 3]])


def test_plus_constant(x: np.ndarray) -> None:
    x_plus = x + np.array([[5.0], [-3.0]])
    np.testing.assert_allclose(Softmax().forward(x), Softmax().forward(x_plus))


def test_softmax_not_overflow() -> None:
    softmax = Softmax()
    a = 1 / (1 + np.e)
    expected_y = [[a, 1 - a], [1 - a, a]]
    with np.errstate(over="raise"):
        y = softmax.forward(np.array([[1000.0, 1001.0], [-1000.0, -1001.0]]))
    np.testing.assert_allclose(y, expected_y)
