import numpy as np
import pytest
from helpers import numerical_grad

from mnn import MSE, CrossEntropy, Loss, Softmax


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


@pytest.mark.parametrize("loss_cls", (MSE, CrossEntropy))
def test_backward_before_forward(loss_cls: type[Loss]) -> None:
    loss = loss_cls()
    with pytest.raises(RuntimeError):
        loss.backward()


@pytest.mark.parametrize(
    ("pred", "target", "forward_return", "backward_return"),
    [
        ([[1.0], [2.0]], [[0.0], [4.0]], 2.5, [[1.0], [-2.0]]),
        ([[3.0], [-1.0], [0.5]], [[1.0], [1.0], [0.5]], 8 / 3, [[4 / 3], [-4 / 3], [0.0]]),
        ([[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]], 7.5, [[0.5, 1.0], [1.5, 2.0]]),
        ([[0.5], [-2.0]], [[0.5], [-2.0]], 0.0, [[0.0], [0.0]]),
    ],
)
def test_mse_forward_backward(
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


@pytest.mark.parametrize(
    ("pred", "label", "loss", "gradient"),
    [
        ([[0, 0, 0, 0]], [2], np.log(4), [[0.25, 0.25, -0.75, 0.25]]),
        (
            [[0, 0], [0, np.log(3)]],
            [0, 1],
            (np.log(2) - np.log(0.75)) / 2,
            [[-0.25, 0.25], [0.125, -0.125]],
        ),
    ],
)
def test_ce_forward_backward(
    pred: list[list[float]], label: list[float], loss: float, gradient: list[list[float]]
) -> None:
    ce_loss = CrossEntropy()
    assert ce_loss.forward(np.array(pred), np.array(label)) == pytest.approx(loss)
    np.testing.assert_allclose(ce_loss.backward(), gradient)


@pytest.mark.parametrize(
    ("pred", "label"),
    [
        ([[0.0, 0.0]], [2]),
        ([[0.0, 0.0]], [-1]),
        ([[0.0, 0.0]], [0.5]),
        ([[0.0, 0.0], [0.0, 0.0]], [0]),
        ([0.0, 0.0], [0]),
        ([[0.0, 0.0]], [[0]]),
    ],
)
def test_value_error_ce_forward(
    pred: list,
    label: list,
) -> None:
    with pytest.raises(ValueError):
        CrossEntropy().forward(np.array(pred), np.array(label))


def test_two_times_backward() -> None:
    x = np.array([[0.0, 0.0, 0.0, 0.0]])
    label = np.array([2])
    ce_loss = CrossEntropy()
    ce_loss.forward(x, label)
    backward1 = ce_loss.backward()
    backward2 = ce_loss.backward()
    np.testing.assert_allclose(backward1, backward2)


def test_ce_float_label() -> None:
    x = np.array([[0.0, 0.0, 0.0, 0.0], [1.3, 2.5, 4.3, 7.8]])
    assert CrossEntropy().forward(x, np.array([0.0, 1.0])) == CrossEntropy().forward(
        x, np.array([0, 1])
    )


def test_ce_gradient() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 4))
    labels = rng.integers(0, 4, size=5)
    ce_loss = CrossEntropy()
    expected_grad = numerical_grad(lambda: ce_loss.forward(logits, labels), logits)
    ce_loss.forward(logits, labels)
    np.testing.assert_allclose(ce_loss.backward(), expected_grad, rtol=1e-5, atol=1e-8)


def test_ce_not_overflow() -> None:
    ce_loss = CrossEntropy()
    with np.errstate(over="raise"):
        loss = ce_loss.forward(np.array([[1000.0, 0.0]]), np.array([1]))
    assert loss == pytest.approx(1000.0)


def test_ce_matches_softmax() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(5, 4))
    labels = rng.integers(0, 4, size=5)
    probs = Softmax().forward(logits)
    expected_loss = -np.log(probs[np.arange(5), labels]).mean()
    assert CrossEntropy().forward(logits, labels) == pytest.approx(expected_loss)
