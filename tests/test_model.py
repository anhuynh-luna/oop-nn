import numpy as np
import pytest

from mnn import MSE, SGD, Dataset, Dense, ReLU, Sequential, Sigmoid


@pytest.fixture
def simple_model() -> Sequential:
    rng = np.random.default_rng(0)
    return Sequential([Dense(2, 4, rng=rng), ReLU(), Dense(4, 1, rng=rng)])


@pytest.fixture
def linear_dataset() -> Dataset:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 2))
    y = (2.0 * X[:, 0] - X[:, 1] + 0.5).reshape(-1, 1)
    return Dataset(X, y)


def test_empty_model() -> None:
    model = Sequential()
    assert len(model) == 0
    assert list(model) == []
    assert model.parameters() == []
    assert repr(model) == "Sequential([])"


def test_container_protocol_and_parameters() -> None:
    rng = np.random.default_rng(0)
    d1 = Dense(2, 3, rng=rng)
    act = ReLU()
    d2 = Dense(3, 1, rng=rng)
    other = Dense(2, 3, rng=rng)
    model = Sequential([d1, act])
    model.add(d2)
    assert len(model) == 3
    assert list(model) == [d1, act, d2]
    assert d1 in model
    assert act in model
    assert d2 in model
    assert other not in model
    params = model.parameters()
    assert len(params) == 4
    assert params == [d1.W, d1.b, d2.W, d2.b]
    assert repr(model).startswith("Sequential([")
    assert repr(model).endswith("])")


def test_add_invalid_layer_raises_type_error() -> None:
    model = Sequential()
    with pytest.raises(TypeError):
        model.add("not a layer")  # type: ignore[arg-type]


def test_add_duplicate_layer_raises_value_error() -> None:
    d = Dense(2, 2, rng=np.random.default_rng(0))
    model = Sequential([d])
    with pytest.raises(ValueError):
        model.add(d)


def test_fit_before_compile_raises(simple_model: Sequential, linear_dataset: Dataset) -> None:
    with pytest.raises(RuntimeError):
        simple_model.fit(linear_dataset, epochs=5)


def test_fit_empty_model_raises(linear_dataset: Dataset) -> None:
    model = Sequential()
    model.compile(loss=MSE(), optimizer=SGD(lr=0.01))
    with pytest.raises(RuntimeError):
        model.fit(linear_dataset, epochs=5)


@pytest.mark.parametrize("bad_epochs", [0, -1, -10])
def test_fit_invalid_epochs_raises(
        simple_model: Sequential,
        linear_dataset: Dataset,
        bad_epochs: int,
) -> None:
    simple_model.compile(loss=MSE(), optimizer=SGD(lr=0.01))
    with pytest.raises(ValueError):
        simple_model.fit(linear_dataset, epochs=bad_epochs)


def test_train_eval_and_predict_mode(simple_model: Sequential) -> None:
    simple_model.eval()
    assert all(not layer.training for layer in simple_model)
    simple_model.train()
    assert all(layer.training for layer in simple_model)
    x = np.ones((3, 2), dtype=np.float64)
    out = simple_model.predict(x)
    assert out.shape == (3, 1)
    assert out.dtype == np.float64
    assert all(not layer.training for layer in simple_model)


def test_fit_reduces_loss(simple_model: Sequential, linear_dataset: Dataset) -> None:
    simple_model.compile(loss=MSE(), optimizer=SGD(lr=0.05))
    losses = simple_model.fit(
        linear_dataset,
        epochs=30,
        batch_size=5,
        rng=np.random.default_rng(42),
    )
    assert len(losses) == 30
    assert np.all(np.isfinite(losses))
    assert losses[-1] < losses[0]
    assert all(not layer.training for layer in simple_model)


def test_fit_is_reproducible_with_seed(linear_dataset: Dataset) -> None:
    def run_once() -> list[float]:
        model_rng = np.random.default_rng(7)
        model = Sequential([Dense(2, 4, rng=model_rng), Sigmoid(), Dense(4, 1, rng=model_rng)])
        model.compile(loss=MSE(), optimizer=SGD(lr=0.1))
        return model.fit(linear_dataset, epochs=10, batch_size=5, rng=np.random.default_rng(99))
    np.testing.assert_allclose(run_once(), run_once())