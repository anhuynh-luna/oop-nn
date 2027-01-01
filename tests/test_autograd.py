import operator
from collections.abc import Callable

import numpy as np
import pytest
from helpers import numerical_grad
from numpy.typing import ArrayLike

from mnn import Dense, Tensor


def check_grad(
    f: Callable[[Tensor, Tensor], Tensor], x: Tensor, y: Tensor, upstream: Tensor
) -> None:
    def loss() -> float:
        return float((f(x, y) * upstream).data.sum())

    expected_x = numerical_grad(loss, x.data)
    expected_y = numerical_grad(loss, y.data)
    (f(x, y) * upstream).backward()
    np.testing.assert_allclose(x.grad, expected_x, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(y.grad, expected_y, rtol=1e-5, atol=1e-8)


def test_leaf_node() -> None:
    t = Tensor(np.array([1.0, 2.0, 3.0]))
    assert t._parents == ()
    assert t._backward_fn is None


def test_forward() -> None:
    a = Tensor(np.array([[1, 2], [3, 4]]))
    b = Tensor(np.array([[5, 6], [7, 8]]))
    np.testing.assert_array_equal((a + b).data, np.array([[6, 8], [10, 12]]))
    np.testing.assert_array_equal((a * b).data, np.array([[5, 12], [21, 32]]))
    np.testing.assert_array_equal((a @ b).data, np.array([[19, 22], [43, 50]]))


def test_reuse_tensor() -> None:
    a = Tensor(np.array([3]))
    b = a * a + a
    b.backward()
    assert a.grad == np.array([7])


def test_order() -> None:
    x = Tensor(np.array([2]))
    y = x * x
    L = y + y * x
    L.backward()
    assert x.grad == np.array([16])


def test_add_mul_backward() -> None:
    a = Tensor(np.array([2]))
    b = Tensor(np.array([3]))
    c = a * b + a
    c.backward()
    assert a.grad == np.array([4])
    assert b.grad == np.array([2])


def test_backward_twice() -> None:
    a = Tensor(np.array([2]))
    b = Tensor(np.array([3]))
    c = a * b + a
    c.backward()
    assert a.grad == np.array([4])
    assert b.grad == np.array([2])
    c.backward()
    assert a.grad == np.array([8])
    assert b.grad == np.array([4])


@pytest.mark.parametrize(
    ("shape", "expected"),
    [((2,), [16, 20]), ((4, 1), [[3], [7], [11], [15]]), ((1, 2), [[16, 20]]), ((1,), [36])],
)
def test_unbroadcast(shape: tuple[int, ...], expected: ArrayLike) -> None:
    grad = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    result = Tensor._unbroadcast(grad, shape)
    assert result.shape == shape
    np.testing.assert_array_equal(result, expected)


def test_same_as_dense() -> None:
    rng = np.random.default_rng(0)
    dense = Dense(3, 2, rng=rng)
    x = rng.normal(size=(4, 3))
    upstream = rng.normal(size=(4, 2))

    dense.forward(x)
    grad_dense = dense.backward(upstream)

    t = Tensor(x)
    W = Tensor(dense.W.data)
    b = Tensor(dense.b.data)
    y = t @ W + b
    (y * Tensor(upstream)).backward()

    np.testing.assert_allclose(y.data, dense.forward(x))
    np.testing.assert_allclose(t.grad, grad_dense)
    np.testing.assert_allclose(W.grad, dense.W.grad)
    np.testing.assert_allclose(b.grad, dense.b.grad)


@pytest.mark.parametrize("f", [operator.add, operator.mul])
@pytest.mark.parametrize(
    ("shape_x", "shape_y"),
    [
        ((4, 2), (4, 2)),
        ((4, 2), (2,)),
        ((4, 2), (4, 1)),
        ((4, 2), (1,)),
        ((4, 1), (1, 2)),
    ],
)
def test_elementwise_gradient_check(
    f: Callable[[Tensor, Tensor], Tensor],
    shape_x: tuple[int, ...],
    shape_y: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(0)
    x = Tensor(rng.normal(size=shape_x))
    y = Tensor(rng.normal(size=shape_y))
    upstream = Tensor(rng.normal(size=(4, 2)))
    check_grad(f, x, y, upstream)


def test_matmul_gradient_check() -> None:
    rng = np.random.default_rng(0)
    x = Tensor(rng.normal(size=(4, 3)))
    y = Tensor(rng.normal(size=(3, 2)))
    upstream = Tensor(rng.normal(size=(4, 2)))
    check_grad(operator.matmul, x, y, upstream)
