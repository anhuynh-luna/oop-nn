import numpy as np
import pytest
from helpers import numerical_grad

from mnn import MSE, Loss


def test_abstract_forward() -> None:
    class LossNoForward(Loss):
        def backward(self) -> np.ndarray:
            return np.ones((3, 2))

    with pytest.raises(TypeError):
        LossNoForward()


def test_abstract_backward() -> None:
    class LossNoBackward(Loss):
        def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
            return 0.0

    with pytest.raises(TypeError):
        LossNoBackward()


def test_backward_before_forward() -> None:
    mse_loss = MSE()
    with pytest.raises(RuntimeError):
        mse_loss.backward()


@pytest.mark.parametrize(
    ("pred", "target", "forward_return", "backward_return"),
    [
        ([[1.0], [2.0]], [[0.0], [4.0]], 2.5, [[1.0], [-2.0]]),
        ([[3.0], [-1.0], [0.5]], [[1.0], [1.0], [0.5]], 8 / 3, [[4 / 3], [-4 / 3], [0.0]]),
        ([[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]], 7.5, [[0.5, 1.0], [1.5, 2.0]]),
        ([[0.5], [-2.0]], [[0.5], [-2.0]], 0.0, [[0.0], [0.0]]),
    ],
)
def test_forward_backward(
    pred: list[list[float]],
    target: list[list[float]],
    forward_return: float,
    backward_return: list[list[float]],
) -> None:
    mse_loss = MSE()
    assert mse_loss.forward(np.array(pred), np.array(target)) == pytest.approx(forward_return)
    np.testing.assert_allclose(mse_loss.backward(), backward_return)


@pytest.mark.parametrize(
    ("pred_shape", "target_shape"),
    [
        ((4, 2), (2, 2)),
        ((3, 1), (1, 3)),
        ((4, 1), (4,)),
    ],
)
def test_shape(pred_shape: tuple, target_shape: tuple) -> None:
    mse_loss = MSE()
    with pytest.raises(ValueError):
        mse_loss.forward(np.ones(pred_shape), np.ones(target_shape))


def test_gradient() -> None:
    rng = np.random.default_rng(0)
    pred = rng.normal(size=(5, 1))
    target = rng.normal(size=(5, 1))
    mse_loss = MSE()
    expected_grad = numerical_grad(lambda: mse_loss.forward(pred, target), pred)
    mse_loss.forward(pred, target)
    np.testing.assert_allclose(mse_loss.backward(), expected_grad, rtol=1e-5, atol=1e-8)
