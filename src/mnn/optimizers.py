"""Các bộ tối ưu hóa cho mạng neuron."""

from abc import ABC, abstractmethod

from mnn.protocols import HasParameters
from mnn.tensor import Tensor


class Optimizer(ABC):
    """Lớp cơ sở trừu tượng cho các bộ tối ưu hóa."""

    def __init__(self, lr: float) -> None:
        """Khởi tạo optimizer với tốc độ học.

        Args:
            lr: Tốc độ học (learning rate), phải lớn hơn 0.
        """
        self.lr = lr

    @property
    def lr(self) -> float:
        """Tốc độ học hiện tại."""
        return self._lr

    @lr.setter
    def lr(self, value: float) -> None:
        """Cập nhật tốc độ học.

        Args:
            value: Giá trị tốc độ học mới.

        Raises:
            ValueError: Nếu ``value <= 0``.
        """
        if value <= 0:
            raise ValueError("lr must be > 0")
        self._lr = value

    def step(self, source: HasParameters) -> None:
        """Cập nhật toàn bộ tham số từ đối tượng hiện thực ``HasParameters``.

        Args:
            source: Layer hoặc mô hình chứa tham số cần cập nhật.
        """
        for p in source.parameters():
            self._update(p)

    @abstractmethod
    def _update(self, p: Tensor) -> None:
        """Cập nhật một tensor tham số (lớp con bắt buộc ghi đè).

        Args:
            p: Tensor tham số cần cập nhật theo ``p.grad``.
        """
        pass

    def __repr__(self) -> str:
        """Trả về chuỗi mô tả optimizer."""
        return f"{type(self).__name__}(lr={self.lr})"


class SGD(Optimizer):
    """Bộ tối ưu Stochastic Gradient Descent cơ bản."""

    def __init__(self, lr: float = 0.01) -> None:
        """Khởi tạo bộ tối ưu SGD.

        Args:
            lr: Tốc độ học, mặc định ``0.01``.
        """
        super().__init__(lr)

    def _update(self, p: Tensor) -> None:
        """Cập nhật tham số theo công thức ``p.data -= lr * p.grad``.

        Args:
            p: Tensor tham số cần cập nhật.
        """
        p.data -= self.lr * p.grad
