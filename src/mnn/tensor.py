"""Tensor: Chỗ chứa giá trị và gradient của nó."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Tensor:
    """Mảng float64 chứa giá trị và gradient của nó.

    Dữ liệu đầu vào dạng mảng và luôn được sao chép để không tạo view.
    Gradient cộng dồn qua mỗi lần backward nên phải gọi zero_grad() trước khi backward.
    Các phép +, *, @ có ghi lại đồ thị tính toán để truyền gradient về.
    Nguồn: cấu trúc đồ thị và duyệt topo theo micrograd,
    https://github.com/karpathy/micrograd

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
        self._parents: tuple[Tensor, ...] = ()
        self._backward_fn: Callable[[], None] | None = None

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

    def __add__(self, other: "Tensor") -> "Tensor":
        """Cộng từng phần tử của hai tensor, có lưu backward để truyền gradient về.

        out = a + b
        d_out/d_a = 1
        d_out/d_b = 1

        Args:
            other: Tensor cần cộng vào.

        Returns:
            Tensor kết quả.
        """
        out = Tensor(self.data + other.data)

        def backward_fn() -> None:
            self.grad += Tensor._unbroadcast(out.grad, self.shape)
            other.grad += Tensor._unbroadcast(out.grad, other.shape)

        out._parents = (self, other)
        out._backward_fn = backward_fn
        return out

    def __mul__(self, other: "Tensor") -> "Tensor":
        """Nhân từng phần tử của hai tensor, có lưu backward để truyền gradient về.

        out = a * b
        d_out/d_a = b
        d_out/d_b = a

        Args:
            other: Tensor cần nhân vào.

        Returns:
            Tensor kết quả.
        """
        out = Tensor(self.data * other.data)

        def backward_fn() -> None:
            self.grad += Tensor._unbroadcast(out.grad * other.data, self.shape)
            other.grad += Tensor._unbroadcast(out.grad * self.data, other.shape)

        out._parents = (self, other)
        out._backward_fn = backward_fn
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        """Nhân ma trận hai tensor, có lưu backward để truyền gradient về.

        out = a @ b
        a.grad += out.grad @ b.T
        b.grad += a.T @ out.grad

        Args:
            other: Tensor cần nhân ma trận vào.

        Returns:
            Tensor kết quả.
        """
        out = Tensor(self.data @ other.data)

        def backward_fn() -> None:
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._parents = (self, other)
        out._backward_fn = backward_fn
        return out

    def backward(self) -> None:
        """Lan truyền ngược gradient từ hàm loss về các tensor cha.

        Bắt đầu từ mảng toàn 1, tức là tính gradient của tổng các phần tử.
        Duyệt theo topo để truyền gradient về các tensor cha.
        Gradient của các tensor đầu vào được cộng dồn.
        """
        order: list[Tensor] = []
        visited: set[int] = set()

        def visit(node: Tensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for parent in node._parents:
                visit(parent)
            order.append(node)

        visit(self)
        order.reverse()

        for node in order:
            if node._backward_fn is not None:
                node.zero_grad()

        self.grad += np.ones_like(self.data)

        for node in order:
            if node._backward_fn is not None:
                node._backward_fn()

    @staticmethod
    def _unbroadcast(grad: NDArray[np.float64], shape: tuple[int, ...]) -> NDArray[np.float64]:
        """Cộng gradient theo các trục đã bị broadcast để khớp shape đầu vào.

        Khi broadcast, một phần tử đầu vào được lặp ở nhiều vị trí của đầu ra,
        cần cộng gradient tại các vị trí đó.

        Args:
            grad: Gradient truyền về, có shape của đầu ra.
            shape: Shape của tensor đầu vào.

        Returns:
            Gradient có shape giống tensor đầu vào.
        """
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)

        for axis, size in enumerate(shape):
            if size == 1:
                grad = grad.sum(axis=axis, keepdims=True)

        return grad
