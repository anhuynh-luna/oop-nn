import numpy as np
import pytest

from mnn import SGD, Optimizer, Tensor


class FakeModel:
    def __init__(self, params: list[Tensor]) -> None:
        self._params = params

    def parameters(self) -> list[Tensor]:
        return self._params


@pytest.fixture
def params() -> list[Tensor]:
    w = Tensor(np.array([1.0, -2.0], dtype=np.float64))
    w.grad[...] = [0.5, -1.0]
    b = Tensor(np.array([0.0, 1.0], dtype=np.float64))
    b.grad[...] = [0.0, 1.0]
    return [w, b]


@pytest.fixture
def fake_model(params: list[Tensor]) -> FakeModel:
    return FakeModel(params)


@pytest.fixture
def sgd() -> SGD:
    return SGD(lr=0.1)


def test_fake_model_exposes_parameters(fake_model: FakeModel, params: list[Tensor]) -> None:
    assert fake_model.parameters() == params


def test_optimizer_is_abstract() -> None:
    with pytest.raises(TypeError):
        Optimizer(lr=0.1)


@pytest.mark.parametrize("bad_lr", [0.0, -0.01, -1.0])
def test_invalid_lr(bad_lr: float) -> None:
    with pytest.raises(ValueError):
        SGD(lr=bad_lr)


def test_lr_property_and_setter(sgd: SGD) -> None:
    assert sgd.lr == 0.1
    sgd.lr = 0.05
    assert sgd.lr == 0.05

    with pytest.raises(ValueError):
        sgd.lr = 0.0


def test_sgd_single_step(sgd: SGD, fake_model: FakeModel, params: list[Tensor]) -> None:
    w, b = params
    sgd.step(fake_model)

    np.testing.assert_allclose(w.data, [0.95, -1.9])
    np.testing.assert_allclose(b.data, [0.0, 0.9])


def test_sgd_multiple_steps() -> None:
    p = Tensor([10.0])
    p.grad[...] = [2.0]
    model = FakeModel([p])
    opt = SGD(lr=0.5)
    opt.step(model)
    opt.step(model)

    np.testing.assert_allclose(p.data, [8.0])


def test_sgd_repr() -> None:
    opt = SGD(lr=0.01)
    assert repr(opt) == "SGD(lr=0.01)"
