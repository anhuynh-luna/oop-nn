"""Mô hình Sequential chứa chuỗi các layer của mạng neuron."""

from collections.abc import Iterable, Iterator

from mnn.layers import Layer
from mnn.tensor import Tensor


class Sequential:
    """Mô hình Sequential chứa chuỗi các layer của mạng neuron."""

    def __init__(self, layers: Iterable[Layer] = ()) -> None:
        """Khởi tạo mô hình Sequential.

        Args:
            layers: Tập các layer ban đầu đưa vào mô hình.
        """
        self._layers: list[Layer] = []
        for layer in layers:
            self.add(layer)

    def add(self, layer: Layer) -> None:
        """Thêm một layer vào cuối mô hình.

        Args:
            layer: Đối tượng kế thừa ``Layer``.

        Raises:
            TypeError: Nếu ``layer`` không phải là ``Layer``.
            ValueError: Nếu ``layer`` đã tồn tại trong mô hình.
        """
        if not isinstance(layer, Layer):
            raise TypeError(f"expected Layer, got {type(layer).__name__}")
        if layer in self:
            raise ValueError(f"{layer} is already in the model")
        self._layers.append(layer)

    def parameters(self) -> list[Tensor]:
        """Trả về toàn bộ tensor tham số của các layer trong mô hình."""
        return [p for layer in self._layers for p in layer.parameters()]

    def __len__(self) -> int:
        """Trả về số lượng layer trong mô hình."""
        return len(self._layers)

    def __iter__(self) -> Iterator[Layer]:
        """Duyệt lần lượt các layer theo thứ tự."""
        return iter(self._layers)

    def __contains__(self, layer: Layer) -> bool:
        """Kiểm tra một layer có nằm trong mô hình theo định danh đối tượng."""
        return any(layer is existing for existing in self._layers)

    def __repr__(self) -> str:
        """Trả về chuỗi mô tả mô hình Sequential."""
        inner = ", ".join(repr(layer) for layer in self._layers)
        return f"Sequential([{inner}])"
