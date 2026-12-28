"""Mô hình Sequential chứa chuỗi các layer của mạng neuron."""

from collections.abc import Iterable, Iterator

import numpy as np
from numpy.typing import NDArray

from mnn.data import Dataset
from mnn.layers import Layer
from mnn.losses import Loss
from mnn.optimizers import Optimizer
from mnn.tensor import Tensor


class Sequential:
    """Mô hình Sequential chứa chuỗi các layer của mạng neuron."""

    def __init__(self, layers: Iterable[Layer] = ()) -> None:
        """Khởi tạo mô hình Sequential.

        Args:
            layers: Tập các layer ban đầu đưa vào mô hình.
        """
        self._layers: list[Layer] = []
        self._loss: Loss | None = None
        self._optimizer: Optimizer | None = None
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

    def compile(self, loss: Loss, optimizer: Optimizer) -> None:
        """Gắn hàm mất mát và bộ tối ưu hóa cho mô hình.

        Args:
            loss: Hàm mất mát kế thừa ``Loss``.
            optimizer: Bộ tối ưu hóa kế thừa ``Optimizer``.
        """
        self._loss = loss
        self._optimizer = optimizer

    def parameters(self) -> list[Tensor]:
        """Trả về toàn bộ tensor tham số của các layer trong mô hình."""
        return [p for layer in self._layers for p in layer.parameters()]

    def train(self) -> None:
        """Chuyển tất cả layer sang chế độ huấn luyện."""
        for layer in self._layers:
            layer.training = True

    def eval(self) -> None:
        """Chuyển tất cả layer sang chế độ đánh giá/ dự đoán."""
        for layer in self._layers:
            layer.training = False

    def fit(
        self,
        dataset: Dataset,
        epochs: int,
        batch_size: int = 32,
        rng: np.random.Generator | None = None,
    ) -> list[float]:
        """Huấn luyện mô hình bằng mini-batch gradient descent.

        Args:
            dataset: Dữ liệu huấn luyện cung cấp ``__len__`` và ``batches``.
            epochs: Số epoch huấn luyện, phải lớn hơn 0.
            batch_size: Kích thước mỗi mini-batch.
            rng: Bộ sinh số ngẫu nhiên để xáo trộn batch.

        Returns:
            Danh sách giá trị loss trung bình của từng epoch.

        Raises:
            RuntimeError: Nếu chưa gọi ``compile`` hoặc mô hình chưa có layer.
            ValueError: Nếu ``epochs <= 0``.
        """
        loss_fn, optimizer = self._require_compiled()
        if not self._layers:
            raise RuntimeError("model has no layers")
        if epochs <= 0:
            raise ValueError("epochs must be > 0")
        rng = rng if rng is not None else np.random.default_rng()
        losses: list[float] = []
        for _ in range(epochs):
            self.train()
            total_loss = 0.0
            for xb, yb in dataset.batches(batch_size, shuffle=True, rng=rng):
                for p in self.parameters():
                    p.zero_grad()
                pred = self._forward(xb)
                target = np.asarray(yb, dtype=np.float64)
                total_loss += loss_fn.forward(pred, target) * len(xb)
                self._backward(loss_fn.backward())
                optimizer.step(self)
            losses.append(total_loss / len(dataset))
        self.eval()
        return losses

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Dự đoán đầu ra cho dữ liệu ``x`` ở chế độ đánh giá.

        Args:
            x: Mảng dữ liệu đầu vào.

        Returns:
            Mảng kết quả dự đoán của mô hình.
        """
        self.eval()
        return self._forward(np.asarray(x, dtype=np.float64))

    def _forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền xuôi qua toàn bộ các layer."""
        for layer in self._layers:
            x = layer.forward(x)
        return x

    def _backward(self, grad: NDArray[np.float64]) -> None:
        """Lan truyền ngược gradient qua toàn bộ các layer."""
        for layer in reversed(self._layers):
            grad = layer.backward(grad)

    def _require_compiled(self) -> tuple[Loss, Optimizer]:
        """Đảm bảo mô hình đã được compile trước khi huấn luyện."""
        if self._loss is None or self._optimizer is None:
            raise RuntimeError("Cần compile trước")
        return self._loss, self._optimizer

    def __len__(self) -> int:
        """Trả về số lượng layer trong mô hình."""
        return len(self._layers)

    def __iter__(self) -> Iterator[Layer]:
        """Duyệt lần lượt các layer theo thứ tự."""
        return iter(self._layers)

    def __contains__(self, layer: object) -> bool:
        """Kiểm tra một layer có nằm trong mô hình theo định danh đối tượng."""
        return any(layer is existing for existing in self._layers)

    def __repr__(self) -> str:
        """Trả về chuỗi mô tả mô hình Sequential."""
        inner = ", ".join(repr(layer) for layer in self._layers)
        return f"Sequential([{inner}])"
