import numpy as np
import pytest
from helpers import numerical_grad

from mnn import Dropout, Sequential


@pytest.fixture
def dropout() -> Dropout:
    return Dropout(0.2, rng=np.random.default_rng(0))


@pytest.fixture
def ones() -> np.ndarray:
    return np.ones((100, 100))


@pytest.fixture
def x() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.normal(size=(4, 3))


@pytest.mark.parametrize("p", [-0.1, 1.0, 1.5])
def test_invalid_p(p: float) -> None:
    with pytest.raises(ValueError):
        Dropout(p)


def test_p_read_only(dropout: Dropout) -> None:
    assert dropout.p == 0.2
    with pytest.raises(AttributeError):
        dropout.p = 0.3


def test_p_zero(ones: np.ndarray) -> None:
    dropout_zero = Dropout(0.0)
    np.testing.assert_equal(dropout_zero.forward(ones), ones)


def test_train_forward(dropout: Dropout, ones: np.ndarray) -> None:
    dropout.training = True
    out = dropout.forward(ones)
    np.testing.assert_allclose(np.unique(out), [0.0, 1.25])
    np.testing.assert_allclose((out == 0.0).mean(), 0.2, atol=0.02)
    np.testing.assert_allclose(out.mean(), 1.0, atol=0.02)


def test_eval_forward(dropout: Dropout, ones: np.ndarray) -> None:
    dropout.training = False
    np.testing.assert_equal(dropout.forward(ones), ones)


def test_random_mask(dropout: Dropout, ones: np.ndarray) -> None:
    mask1 = dropout.forward(ones)
    mask2 = dropout.forward(ones)
    assert not np.array_equal(mask1, mask2)


def test_backward_before_forward(dropout: Dropout) -> None:
    with pytest.raises(RuntimeError):
        dropout.backward(np.ones((100, 100)))


def test_backward_same_mask(dropout: Dropout, ones: np.ndarray) -> None:
    np.testing.assert_equal(dropout.forward(ones), dropout.backward(ones))


def test_seed(ones: np.ndarray) -> None:
    dropout1 = Dropout(0.2, rng=np.random.default_rng(0))
    dropout2 = Dropout(0.2, rng=np.random.default_rng(0))
    np.testing.assert_equal(dropout1.forward(ones), dropout2.forward(ones))


def test_x_unchange(dropout: Dropout, ones: np.ndarray) -> None:
    x = ones.copy()
    dropout.forward(x)
    np.testing.assert_equal(x, ones)


def test_predict(dropout: Dropout, ones: np.ndarray) -> None:
    model = Sequential([dropout])
    np.testing.assert_equal(model.predict(ones), ones)


def test_gradient_check(x: np.ndarray) -> None:
    dropout_test1 = Dropout(0.2, rng=np.random.default_rng(2))
    grad = np.random.default_rng(2).normal(size=x.shape)

    def loss() -> float:
        dropout_test2 = Dropout(0.2, rng=np.random.default_rng(2))
        return float((dropout_test2.forward(x) * grad).sum())

    expected_grad = numerical_grad(loss, x)
    dropout_test1.forward(x)
    actual_grad = dropout_test1.backward(grad)
    np.testing.assert_allclose(actual_grad, expected_grad, atol=1e-6)
