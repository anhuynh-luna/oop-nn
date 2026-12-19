"""Chứa các class loss của mạng neuron."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class Loss(ABC):
    """Class Loss trừu tượng, tính hàm mất mát.

    Class con cần khởi tạo init và định nghĩa forward, backward.
    Cần lưu pred và target ở forward để dùng cho backward.
    """

    @abstractmethod
    def forward(self, pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
        """Tính giá trị loss ở bước cuối.

        Args:
            pred: Mảng chứa các giá trị model dự đoán,
                shape: (N, out_features).
            target: Mảng chứa các giá trị thực tế,
                shape: do từng loss quyết định.

        Returns:
            Giá trị loss trung bình trên batch.
        """
        ...

    @abstractmethod
    def backward(self) -> NDArray[np.float64]:
        """Tính giá trị đạo hàm của loss theo kết quả dự đoán.

        Returns:
            Gradient của loss theo pred, cùng shape với pred,
                đã chia kích thước batch.
        """
        ...


class MSE(Loss):
    """Hàm loss sai số bình phương trung bình.

    L = mean((pred - target) ** 2)
    """

    def __init__(self) -> None:
        """Khởi tạo class với mảng dự đoán và kết quả là None."""
        self._pred: NDArray[np.float64] | None = None
        self._target: NDArray[np.float64] | None = None

    def forward(self, pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
        """Tính giá trị loss ở bước cuối.

        Lưu lại mảng dự đoán và mảng kết quả để tính backward.

        Args:
            pred: Mảng chứa các giá trị model dự đoán,
                shape: (N, out_features).
            target: Mảng chứa các giá trị thực tế,
                shape: (N, out_features).

        Returns:
            Trung bình bình phương chênh lệch dự đoán và thực tế.

        Raises:
            ValueError: Mảng dự đoán và mảng thực tế khác kích thước,
                tránh numpy broadcast (N, 1) với (N,) thành (N, N).
        """
        if target.shape != pred.shape:
            raise ValueError(f"Lỗi khác kích thước: {target.shape} != {pred.shape}.")
        self._pred = pred
        self._target = target
        return float(np.mean((self._pred - self._target) ** 2))

    def backward(self) -> NDArray[np.float64]:
        """Tính giá trị đạo hàm của loss theo kết quả dự đoán.

        Returns:
            Mảng chứa các đạo hàm, 2 * (pred - target) / số phần tử,
                cùng shape với pred.

        Raises:
            RuntimeError: Khi gọi backward trước forward.
        """
        if self._pred is None or self._target is None:
            raise RuntimeError("Lỗi gọi backward trước forward.")
        return 2.0 * (self._pred - self._target) / self._pred.size
