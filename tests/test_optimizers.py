import numpy as np
import pytest

from mnn import SGD, Adam, Optimizer, SGDm, Tensor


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

def test_sgdm_inherits_sgd() -> None:
    assert issubclass(SGDm, SGD)


@pytest.mark.parametrize("bad_beta", [-0.1, 1.0, 1.5])
def test_sgdm_invalid_beta(bad_beta: float) -> None:
    with pytest.raises(ValueError):
        SGDm(lr=0.1, beta=bad_beta)


def test_sgdm_invalid_lr() -> None:
    with pytest.raises(ValueError):
        SGDm(lr=0.0, beta=0.9)


def test_sgdm_two_steps_momentum() -> None:
    p = Tensor([10.0])
    p.grad[...] = [2.0]
    model = FakeModel([p])
    opt = SGDm(lr=0.1, beta=0.5)

    # Bước 1: v1 = 0.5 * 0 - 0.1 * 2 = -0.2 -> p = 9.8
    opt.step(model)
    np.testing.assert_allclose(p.data, [9.8])

    # Bước 2: v2 = 0.5 * (-0.2) - 0.1 * 2 = -0.3 -> p = 9.5
    opt.step(model)
    np.testing.assert_allclose(p.data, [9.5])


def test_sgdm_separate_velocity_per_parameter(fake_model: FakeModel, params: list[Tensor]) -> None:
    w, b = params
    opt = SGDm(lr=0.1, beta=0.5)
    opt.step(fake_model)
    opt.step(fake_model)

    # w: grad=[0.5, -1.0] -> v2=[-0.075, 0.15], total=[-0.125, 0.25]
    np.testing.assert_allclose(w.data, [0.875, -1.75])
    # b: grad=[0.0, 1.0] -> v2=[0.0, -0.15], total=[0.0, -0.25]
    np.testing.assert_allclose(b.data, [0.0, 0.75])


def test_sgdm_repr() -> None:
    opt = SGDm(lr=0.01, beta=0.9)
    assert repr(opt) == "SGDm(lr=0.01, beta=0.9)"


def test_adam_inherits_optimizer() -> None:
    assert issubclass(Adam, Optimizer)


@pytest.mark.parametrize("bad_lr", [0.0, -0.01])
def test_adam_invalid_lr(bad_lr: float) -> None:
    with pytest.raises(ValueError):
        Adam(lr=bad_lr)


@pytest.mark.parametrize("bad_beta", [-0.1, 1.0, 1.5])
def test_adam_invalid_beta(bad_beta: float) -> None:
    with pytest.raises(ValueError):
        Adam(beta1=bad_beta)
    with pytest.raises(ValueError):
        Adam(beta2=bad_beta)


@pytest.mark.parametrize("bad_eps", [0.0, -1e-8])
def test_adam_invalid_eps(bad_eps: float) -> None:
    with pytest.raises(ValueError):
        Adam(eps=bad_eps)


def test_adam_two_steps_hand_calculated() -> None:
    p = Tensor([10.0])
    p.grad[...] = [2.0]
    model = FakeModel([p])
    opt = Adam(lr=0.3, beta1=0.5, beta2=0.5, eps=1.0)

    # Bước 1 (t=1): m1 = 1.0 -> m_hat = 2.0; v1 = 2.0 -> v_hat = 4.0
    # p1 = 10.0 - 0.3 * 2.0 / (sqrt(4.0) + 1.0) = 9.8
    opt.step(model)
    np.testing.assert_allclose(p.data, [9.8])

    # Bước 2 (t=2): m2 = 1.5 -> m_hat = 2.0; v2 = 3.0 -> v_hat = 4.0
    # p2 = 9.8 - 0.3 * 2.0 / (sqrt(4.0) + 1.0) = 9.6
    opt.step(model)
    np.testing.assert_allclose(p.data, [9.6])


def test_adam_second_step_zero_grad_still_moves() -> None:
    p = Tensor([10.0])
    p.grad[...] = [2.0]
    model = FakeModel([p])
    opt = Adam(lr=0.3, beta1=0.5, beta2=0.5, eps=1.0)

    # Bước 1 (t=1, g=2.0): m1 = 1.0, v1 = 2.0 -> p1 = 9.8
    opt.step(model)
    np.testing.assert_allclose(p.data, [9.8])

    # Bước 2 (t=2, g=0.0): m2 = 0.5 -> m_hat = 2/3; v2 = 1.0 -> v_hat = 4/3
    # p2 = 9.8 - 0.3 * (2/3) / (sqrt(4/3) + 1.0) = 9.8 - 0.2 / (sqrt(4/3) + 1.0)
    p.grad[...] = [0.0]
    opt.step(model)
    expected = 9.8 - 0.2 / (np.sqrt(4.0 / 3.0) + 1.0)
    np.testing.assert_allclose(p.data, [expected])


def test_adam_zero_grad_from_start() -> None:
    p = Tensor([5.0])
    p.grad[...] = [0.0]
    opt = Adam(lr=0.1)
    opt.step(FakeModel([p]))

    assert np.all(np.isfinite(p.data))
    np.testing.assert_allclose(p.data, [5.0])


def test_adam_separate_state_per_parameter() -> None:
    w = Tensor([10.0])
    w.grad[...] = [2.0]
    b = Tensor([10.0])
    b.grad[...] = [2.0]
    opt = Adam(lr=0.3, beta1=0.5, beta2=0.5, eps=1.0)

    # w chạy 2 bước (t=2 -> 9.6), b chỉ chạy 1 bước (t=1 -> 9.8)
    opt.step(FakeModel([w]))
    opt.step(FakeModel([w]))
    opt.step(FakeModel([b]))

    np.testing.assert_allclose(w.data, [9.6])
    np.testing.assert_allclose(b.data, [9.8])


def test_adam_repr() -> None:
    opt = Adam(lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)
    assert repr(opt) == "Adam(lr=0.001, beta1=0.9, beta2=0.999, eps=1e-08)"

