import numpy as np
import pytest

from mnn import Sequential
from mnn.demo import train_xor

XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_Y = np.array([0, 1, 1, 0])


@pytest.fixture(scope="module")
def xor_result() -> tuple[Sequential, list[float]]:
    return train_xor(seed=0)


def test_xor_loss_decreases(xor_result: tuple[Sequential, list[float]]) -> None:
    _, losses = xor_result
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.01


def test_xor_predicts(xor_result: tuple[Sequential, list[float]]) -> None:
    model, _ = xor_result
    probs = model.predict(XOR_X).ravel()
    predicted = (probs > 0.5).astype(int)
    np.testing.assert_array_equal(predicted, XOR_Y)


def test_xor_len_losses(xor_result: tuple[Sequential, list[float]]) -> None:
    _, losses = xor_result
    assert len(losses) == 2000


def test_xor_seed() -> None:
    _, losses_first = train_xor(seed=0)
    _, losses_second = train_xor(seed=0)
    np.testing.assert_array_equal(losses_first, losses_second)
