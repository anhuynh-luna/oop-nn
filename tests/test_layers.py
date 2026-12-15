import numpy as np
import pytest

from mnn import Layer


class DummyLayer(Layer):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return x

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad


def test_init_layer() -> None:
    with pytest.raises(TypeError):
        Layer()


def test_counter_of_layer() -> None:
    dummy_layer_1 = DummyLayer()
    dummy_layer_2 = DummyLayer()
    assert dummy_layer_1.name.startswith("dummylayer_")
    assert dummy_layer_1.name != dummy_layer_2.name
    assert int(dummy_layer_2.name.split("_")[1]) - int(dummy_layer_1.name.split("_")[1]) == 1


def test_default_training() -> None:
    assert DummyLayer().training is True


def test_default_parameters() -> None:
    assert DummyLayer().parameters() == []


def test_abstract_method() -> None:
    class NoForwardLayer(Layer):
        def backward(self, grad: np.ndarray) -> np.ndarray:
            return grad

    class NoBackwardLayer(Layer):
        def forward(self, x: np.ndarray) -> np.ndarray:
            return x

    with pytest.raises(TypeError):
        NoForwardLayer()
    
    with pytest.raises(TypeError):
        NoBackwardLayer()
