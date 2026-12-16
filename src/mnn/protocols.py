"""Protocol mô tả đối tượng có tham số cần học; Optimizer nhận mọi đối tượng thoả."""

from typing import Protocol

from mnn.tensor import Tensor


class HasParameters(Protocol):
    """Đối tượng có tham số cần học."""

    def parameters(self) -> list[Tensor]:
        """Trả về các tham số cần học của đối tượng."""
        ...
