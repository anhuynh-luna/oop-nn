"""Tensor: Chỗ chứa giá trị và gradient của nó."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Tensor:
    """Mảng float64 chứa giá trị và gradient của nó.

    Dữ liệu đầu vào dạng mảng và luôn được sao chép để không tạo view.
    Gradient cộng dồn qua mỗi lần backward nên phải gọi zero_grad() trước khi backward.

    Attributes:
        data: Giá trị của tensor, có kiểu float64.
        grad: Gradient của hàm loss ứng với data, luôn có shape giống data.
    """

    def __init__(self, data: ArrayLike) -> None:
        """Tạo tensor từ dữ liệu dạng mảng.

        Args:
            data: Dữ liệu dạng mảng, được sao chép và chuyển thành mảng float64.
        """
        self.data: NDArray[np.float64] = np.array(data, dtype=np.float64)
        self.grad: NDArray[np.float64] = np.zeros_like(self.data)

    @property
    def shape(self) -> tuple[int, ...]:
        """Kích thước của tensor."""
        return self.data.shape

    def zero_grad(self) -> None:
        """Đặt gradient về 0."""
        self.grad.fill(0.0)

    def __repr__(self) -> str:
        """Hiển thị shape của tensor."""
        return f"Tensor(shape={self.shape})"

