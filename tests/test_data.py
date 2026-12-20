from pathlib import Path

import numpy as np
import pytest

from mnn.data import Dataset


@pytest.fixture
def sample_dataset() -> Dataset:
    X = np.arange(12, dtype=np.float64).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    return Dataset(X, y)


def test_init_and_properties(sample_dataset: Dataset) -> None:
    assert len(sample_dataset) == 6
    assert sample_dataset.X.shape == (6, 2)
    assert sample_dataset.y.shape == (6,)


@pytest.mark.parametrize(
    ("X", "y"),
    [
        (np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0])),
        (np.ones((3, 2)), np.array([0, 1])),
    ],
)
def test_init_invalid_shapes(X: np.ndarray, y: np.ndarray) -> None:
    with pytest.raises(ValueError):
        Dataset(X, y)


def test_from_csv_with_and_without_header(tmp_path: Path) -> None:
    with_header = tmp_path / "with_header.csv"
    with_header.write_text("x1,x2,label\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n", encoding="utf-8")

    no_header = tmp_path / "no_header.csv"
    no_header.write_text("0,0,0\n0,1,1\n1,0,1\n1,1,0\n", encoding="utf-8")

    ds_header = Dataset.from_csv(with_header)
    ds_plain = Dataset.from_csv(no_header)

    assert len(ds_header) == 4
    assert ds_header.X.shape == (4, 2)
    np.testing.assert_allclose(ds_header.X, ds_plain.X)
    np.testing.assert_array_equal(ds_header.y, ds_plain.y)


def test_batches_deterministic_and_remainder(sample_dataset: Dataset) -> None:
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)

    batches_a = list(sample_dataset.batches(batch_size=4, shuffle=True, rng=rng_a))
    batches_b = list(sample_dataset.batches(batch_size=4, shuffle=True, rng=rng_b))

    assert [len(xb) for xb, _ in batches_a] == [4, 2]
    for (xa, ya), (xb, yb) in zip(batches_a, batches_b, strict=True):
        np.testing.assert_allclose(xa, xb)
        np.testing.assert_array_equal(ya, yb)

    ordered = list(sample_dataset.batches(batch_size=3, shuffle=False))
    np.testing.assert_allclose(ordered[0][0], sample_dataset.X[:3])
    np.testing.assert_allclose(ordered[1][0], sample_dataset.X[3:])


@pytest.mark.parametrize("bad_batch_size", [0, -1, -5])
def test_batches_invalid_size(sample_dataset: Dataset, bad_batch_size: int) -> None:
    with pytest.raises(ValueError):
        list(sample_dataset.batches(batch_size=bad_batch_size))


def test_split_deterministic_and_sizes(sample_dataset: Dataset) -> None:
    train, test = sample_dataset.split(ratio=1 / 3, rng=np.random.default_rng(7))
    assert len(train) + len(test) == len(sample_dataset)
    assert len(test) == 2
    assert isinstance(train, Dataset)
    assert isinstance(test, Dataset)


@pytest.mark.parametrize("bad_ratio", [0.0, 1.0, -0.2, 1.5])
def test_split_invalid_ratio(sample_dataset: Dataset, bad_ratio: float) -> None:
    with pytest.raises(ValueError):
        sample_dataset.split(ratio=bad_ratio)


def test_split_too_small() -> None:
    tiny = Dataset(np.array([[1.0, 2.0]]), np.array([1]))
    with pytest.raises(ValueError):
        tiny.split(ratio=0.5)