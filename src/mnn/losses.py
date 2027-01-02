"""Chứa các class loss của mạng neuron."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

Target = NDArray[np.float64] | NDArray[np.int64]


class Loss(ABC):
    """Class Loss trừu tượng, tính hàm mất mát.

    Class con cần khởi tạo init và định nghĩa forward, backward.
    Cần lưu pred và target ở forward để dùng cho backward.
    """

    @abstractmethod
    def forward(self, pred: NDArray[np.float64], target: Target) -> float:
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

    def forward(self, pred: NDArray[np.float64], target: Target) -> float:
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
        target = target.astype(np.float64)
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


class CrossEntropy(Loss):
    """Hàm loss entropy chéo.

    Chỉ nhận logits, không nhận xác suất.
    L = mean(-log(y_prob[i, label_i])), trung bình trên các mẫu i.
    Nguồn: Andrew Ng, Machine Learning Specialization (DeepLearning.AI, Stanford),
    khoá Advanced Learning Algorithms, tuần 2, video "Improved implementation of softmax",
    https://www.coursera.org/learn/advanced-learning-algorithms
    Trừ max để không tràn số theo CS231n, mục Numeric stability,
    https://cs231n.github.io/linear-classify/
    """

    def __init__(self) -> None:
        """Khởi tạo class với mảng xác suất và mảng nhãn là None."""
        self._probs: NDArray[np.float64] | None = None
        self._labels: NDArray[np.int64] | None = None

    def forward(self, pred: NDArray[np.float64], target: Target) -> float:
        """Tính giá trị loss ở bước cuối.

        Lưu lại mảng xác suất và mảng nhãn để tính backward.

        Args:
            pred: Mảng chứa các giá trị logits model dự đoán,
                shape: (N, C).
            target: Mảng chứa các giá trị thực tế,
                shape: (N,).

        Returns:
            Giá trị trung bình -log xác suất của lớp đúng.

        Raises:
            ValueError:
                Số chiều của mảng dự đoán khác 2.
                Số chiều của mảng thực tế khác 1.
                Mảng dự đoán và mảng thực tế không khớp số lượng mẫu.
                Mảng thực tế chứa giá trị không nguyên.
                Mảng thực tế chứa giá trị vượt ngoài số nhãn.
        """
        if pred.ndim != 2:
            raise ValueError("Lỗi kích thước mảng đầu vào.")
        if target.ndim != 1:
            raise ValueError("Lỗi kích thước mảng nhãn.")
        if len(pred) != len(target):
            raise ValueError("Lỗi không khớp số mẫu.")
        if not np.all(target == np.round(target)):
            raise ValueError("Lỗi mảng nhãn chứa giá trị không nguyên.")
        if not np.all((target >= 0) & (target < pred.shape[1])):
            raise ValueError("Lỗi giá trị mảng nhãn vượt ngoài số nhãn.")
        labels = target.astype(np.int64)
        s = pred - pred.max(axis=1, keepdims=True)
        lse = np.log(np.exp(s).sum(axis=1, keepdims=True))
        log_p = s - lse
        self._probs = np.exp(log_p)
        self._labels = labels
        return float(-log_p[np.arange(labels.shape[0]), labels].mean())

    def backward(self) -> NDArray[np.float64]:
        """Tính giá trị của đạo hàm loss theo kết quả dự đoán.

        Returns:
            Mảng chứa các đạo hàm, (p - onehot) / N,
                shape: (N, C).

        Raises:
            RuntimeError: Khi gọi backward trước forward.
        """
        if self._probs is None or self._labels is None:
            raise RuntimeError("Lỗi gọi backward trước forward.")
        grad = self._probs.copy()
        grad[np.arange(self._labels.shape[0]), self._labels] -= 1
        grad /= self._labels.shape[0]
        return grad
