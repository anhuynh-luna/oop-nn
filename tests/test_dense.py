from collections.abc import Callable

import numpy as np
import pytest

from mnn import Dense, he_normal, xavier_normal


def numerical_grad(f: Callable[[], float], arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(arr)
    for i in np.ndindex(arr.shape):
        original = arr[i]
        arr[i] = original + eps
        loss_plus = f()
        arr[i] = original - eps
        loss_minus = f()
        arr[i] = original
        grad[i] = (loss_plus - loss_minus) / (2 * eps)
    return grad


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def rng_dense(rng: np.random.Generator) -> Dense:
    return Dense(3, 2, rng=rng)


@pytest.fixture
def x(rng: np.random.Generator) -> np.ndarray:
    return rng.normal(size=(4, 3))


@pytest.fixture
def manual_dense() -> Dense:
    dense = Dense(3, 2)
    dense.W.data[...] = [[1, 2], [3, 4], [5, 6]]
    dense.b.data[...] = [10, 20]
    return dense


@pytest.fixture
def upstream(rng: np.random.Generator) -> np.ndarray:
    return rng.normal(size=(4, 2))


def analytic_grad(dense: Dense, x: np.ndarray, upstream: np.ndarray) -> np.ndarray:
    dense.W.zero_grad()
    dense.b.zero_grad()
    dense.forward(x)
    return dense.backward(upstream)


@pytest.mark.parametrize(
    ("ins", "outs"),
    [
        (0, 3),
        (2, 0),
        (-1, 2),
        (0, 0),
    ],
)
def test_invalid_shape(ins: int, outs: int) -> None:
    with pytest.raises(ValueError):
        Dense(ins, outs)


def test_read_only_property(rng_dense: Dense) -> None:
    with pytest.raises(AttributeError):
        rng_dense.in_features = 2

    with pytest.raises(AttributeError):
        rng_dense.out_features = 3


def test_shape(rng_dense: Dense) -> None:
    assert rng_dense.W.shape == (3, 2)
    assert rng_dense.b.shape == (2,)
    assert rng_dense.in_features == 3
    assert rng_dense.out_features == 2


def test_seed() -> None:
    dense1 = Dense(5, 8, rng=np.random.default_rng(37))
    dense2 = Dense(5, 8, rng=np.random.default_rng(37))
    np.testing.assert_array_equal(dense1.W.data, dense2.W.data)


def test_function_as_param() -> None:
    def random_init(ins: int, outs: int, rng: np.random.Generator) -> np.ndarray:
        return np.ones((ins, outs))

    dense = Dense(3, 9, init=random_init)
    np.testing.assert_array_equal(dense.W.data, np.ones((3, 9)))


def test_forward_shape(rng_dense: Dense, x: np.ndarray) -> None:
    assert rng_dense.forward(x).shape == (4, 2)


def test_manual_forward(manual_dense: Dense) -> None:
    x = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    expected_output = [[19, 32], [11, 22]]
    output = manual_dense.forward(x)
    np.testing.assert_array_equal(output, expected_output)


def test_backward_shape(rng_dense: Dense, x: np.ndarray) -> None:
    rng_dense.forward(x)
    grad = rng_dense.backward(np.ones((4, 2)))
    assert grad.shape == (4, 3)
    assert rng_dense.W.grad.shape == (3, 2)
    assert rng_dense.b.grad.shape == (2,)


def test_manual_backward(manual_dense: Dense) -> None:
    x = np.array([[1.0, 1.0, 1.0]])
    manual_dense.forward(x)
    grad = manual_dense.backward(np.array([[1.0, 1.0]]))
    np.testing.assert_array_equal(grad, [[3, 7, 11]])
    np.testing.assert_array_equal(manual_dense.W.grad, [[1, 1], [1, 1], [1, 1]])
    np.testing.assert_array_equal(manual_dense.b.grad, [1, 1])


def test_backward_before_forward() -> None:
    dense = Dense(4, 5)
    with pytest.raises(RuntimeError):
        dense.backward(np.ones((1, 5)))


def test_parameters(rng_dense: Dense) -> None:
    parameters = rng_dense.parameters()
    assert len(parameters) == 2
    assert parameters[0] is rng_dense.W
    assert parameters[1] is rng_dense.b


def test_gradient_accumulates(rng_dense: Dense, x: np.ndarray) -> None:
    upstream = np.ones((4, 2))
    rng_dense.forward(x)
    rng_dense.backward(upstream)
    W_grad_once = rng_dense.W.grad.copy()
    b_grad_once = rng_dense.b.grad.copy()

    rng_dense.backward(upstream)

    np.testing.assert_allclose(rng_dense.W.grad, 2 * W_grad_once)
    np.testing.assert_allclose(rng_dense.b.grad, 2 * b_grad_once)


@pytest.mark.parametrize(
    ("init", "expected_sd"),
    [
        (he_normal, np.sqrt(2 / 400)),
        (xavier_normal, np.sqrt(2 / 700)),
    ],
)
def test_init_sd(
    init: Callable[[int, int, np.random.Generator], np.ndarray], expected_sd: float
) -> None:
    dense = Dense(400, 300, rng=np.random.default_rng(0), init=init)
    np.testing.assert_allclose(dense.W.data.std(), expected_sd, rtol=0.05)


def test_gradient_check_W(rng_dense: Dense, x: np.ndarray, upstream: np.ndarray) -> None:
    def loss() -> float:
        return float((rng_dense.forward(x) * upstream).sum())

    expected_grad = numerical_grad(loss, rng_dense.W.data)
    analytic_grad(rng_dense, x, upstream)
    np.testing.assert_allclose(rng_dense.W.grad, expected_grad, rtol=1e-5, atol=1e-8)


def test_gradient_check_b(rng_dense: Dense, x: np.ndarray, upstream: np.ndarray) -> None:
    def loss() -> float:
        return float((rng_dense.forward(x) * upstream).sum())

    expected_grad = numerical_grad(loss, rng_dense.b.data)
    analytic_grad(rng_dense, x, upstream)
    np.testing.assert_allclose(rng_dense.b.grad, expected_grad, rtol=1e-5, atol=1e-8)


def test_gradient_check_x(rng_dense: Dense, x: np.ndarray, upstream: np.ndarray) -> None:
    def loss() -> float:
        return float((rng_dense.forward(x) * upstream).sum())

    expected_grad = numerical_grad(loss, x)
    x_grad = analytic_grad(rng_dense, x, upstream)
    np.testing.assert_allclose(x_grad, expected_grad, rtol=1e-5, atol=1e-8)
