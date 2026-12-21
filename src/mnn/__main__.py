"""Điểm chạy của package mnn, huấn luyện bài toán XOR qua `python -m mnn`."""

from pathlib import Path

import numpy as np

from mnn.data import Dataset
from mnn.layers import Dense, ReLU, Sigmoid, xavier_normal
from mnn.losses import MSE
from mnn.model import Sequential
from mnn.optimizers import SGD

DEFAULT_XOR_PATH = Path(__file__).resolve().parents[2] / "data" / "xor.csv"


def train_xor(
    data_path: str | Path = DEFAULT_XOR_PATH,
    epochs: int = 2000,
    lr: float = 0.5,
    seed: int = 42,
) -> tuple[Sequential, list[float]]:
    """Huấn luyện mô hình Sequential trên tập dữ liệu XOR.

    Args:
        data_path: Đường dẫn tới file CSV dữ liệu XOR.
        epochs: Số epoch huấn luyện.
        lr: Tốc độ học cho SGD.
        seed: Seed cho bộ sinh số ngẫu nhiên.

    Returns:
        Bộ ``(model, losses)`` sau huấn luyện.
    """
    rng = np.random.default_rng(seed)
    raw = Dataset.from_csv(data_path)
    dataset = Dataset(raw.X, raw.y.reshape(-1, 1))
    model = Sequential(
        [
            Dense(2, 8, rng=rng),
            ReLU(),
            Dense(8, 1, rng=rng, init=xavier_normal),
            Sigmoid(),
        ]
    )
    model.compile(loss=MSE(), optimizer=SGD(lr=lr))
    losses = model.fit(dataset, epochs=epochs, batch_size=len(dataset), rng=rng)
    return model, losses


def main() -> None:
    """Chạy huấn luyện XOR và in kết quả dự đoán."""
    raw = Dataset.from_csv(DEFAULT_XOR_PATH)
    model, losses = train_xor(DEFAULT_XOR_PATH)
    preds = model.predict(raw.X)

    print(f"Loss ban đầu: {losses[0]:.4f} -> Loss cuối: {losses[-1]:.4f}")
    for x_row, y_true, y_pred in zip(raw.X, raw.y, preds, strict=True):
        label = int(y_pred[0] >= 0.5)
        print(
            f"Input: {x_row.tolist()} | Thực tế: {int(y_true)} | Dự đoán: {y_pred[0]:.4f} ({label})"
        )


if __name__ == "__main__":
    main()
