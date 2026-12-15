"""Chứa các loại Layer của mạng neuron."""

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from mnn.tensor import Tensor


class Layer(ABC):
    """Class Layer trừu tượng, một bước biến đổi trong chuỗi tính toán của mạng.

    Class con cần cài forward, backward; nếu có tham số thì ghi đè parameters.

    Attributes:
        training: Cờ báo đang train hay inference, dùng cho Dropout.
        name: Tên của layer, cấu trúc <loại layer>_<số thứ tự>.
    """
    _counter: ClassVar[dict[str, int]] = {}

    def __init__(self) -> None:
        """Khởi tạo Layer."""
        self.training = True
        name = type(self).__name__.lower()
        no = Layer._counter.get(name, 0) + 1
        Layer._counter[name] = no
        self.name = f"{name}_{no}"

    @abstractmethod
    def forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền xuôi giá trị qua layer này.

        Class con lưu lại những gì cần cho backward.

        Args:
            x: Mảng giá trị đầu ra của layer liền trước (hoặc mảng input),
                shape: (N, in_features)

        Returns:
            Mảng giá trị đầu ra sau tính toán, layer liền sau nhận (hoặc xuất output),
                shape: (N, out_features)
        """
        ...

    @abstractmethod
    def backward(self, grad: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền ngược gradient qua layer này.

        Class con phải cộng dồn gradient của tham số vào tensor.grad.
        Không chia kích thước batch, chia ở loss.

        Args:
            grad: Gradient của loss theo đầu ra của layer,
                shape: (N, out_features).

        Returns:
            Gradient của loss theo đầu vào của layer,
                shape: (N, in_features).
        """
        ...

    def parameters(self) -> list[Tensor]:
        """Trả về các tensor cần học, mặc định là list rỗng.

        Layer có tham số thì ghi đè.
        """
        return []
