"""Chứa các loại Layer của mạng neuron."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from mnn.tensor import Tensor


def he_normal(
    in_features: int,
    out_features: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Khởi tạo ma trận trọng số theo He Normal.

    Độ lệch chuẩn sqrt(2 / in_features).
    Nguồn: He et al. (2015), mục 2.2,
    https://arxiv.org/abs/1502.01852

    Args:
        in_features: Số đặc trưng đầu vào.
        out_features: Số đặc trưng đầu ra.
        rng: Bộ sinh số ngẫu nhiên.

    Returns:
        Ma trận trọng số, shape `(in_features, out_features)`.
    """
    sd = np.sqrt(2.0 / in_features)
    return rng.normal(0.0, sd, size=(in_features, out_features))


def xavier_normal(
    in_features: int,
    out_features: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Khởi tạo ma trận trọng số theo Xavier Normal.

    Độ lệch chuẩn sqrt(2 / (in_features + out_features)).
    Bài gốc dùng phân phối đều, ở đây dùng phân phối chuẩn cùng độ lệch chuẩn.
    Nguồn: Glorot & Bengio (2010), mục 4.2.1,
    https://proceedings.mlr.press/v9/glorot10a.html

    Args:
        in_features: Số đặc trưng đầu vào.
        out_features: Số đặc trưng đầu ra.
        rng: Bộ sinh số ngẫu nhiên.

    Returns:
        Ma trận trọng số, shape `(in_features, out_features)`.
    """
    sd = np.sqrt(2.0 / (in_features + out_features))
    return rng.normal(0.0, sd, size=(in_features, out_features))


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
                shape: (N, in_features).

        Returns:
            Mảng giá trị đầu ra sau tính toán, layer liền sau nhận (hoặc xuất output),
                shape: (N, out_features).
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


class Dense(Layer):
    """Layer Dense biến đổi tuyến tính y = x @ W + b.

    Không gán lại W, b sau khi tạo, optimizer theo dõi chúng qua id.

    Attributes:
        in_features: Số đặc trưng đầu vào.
        out_features: Số đặc trưng đầu ra.
        W: Tensor trọng số, shape (in_features, out_features).
        b: Tensor bias, shape (out_features,).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator | None = None,
        init: Callable[[int, int, np.random.Generator], NDArray[np.float64]] = he_normal,
    ) -> None:
        """Khởi tạo layer Dense với trọng số ngẫu nhiên và bias bằng 0.

        Args:
            in_features: Số đặc trưng đầu vào.
            out_features: Số đặc trưng đầu ra.
            rng: Bộ sinh số ngẫu nhiên, không truyền vào thì bộ mới không seed.
            init: Hàm khởi tạo trọng số.

        Raises:
            ValueError: Nếu `in_features` hoặc `out_features` không phải số dương.
        """
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"Kích thước phải lớn hơn 0. Nhận {in_features} và {out_features}.")
        self._in_features = in_features
        self._out_features = out_features

        if rng is None:
            rng = np.random.default_rng()
        self.W = Tensor(init(in_features, out_features, rng))
        self.b = Tensor(np.zeros(out_features))
        self._x: NDArray[np.float64] | None = None

    @property
    def in_features(self) -> int:
        """Số đặc trưng đầu vào."""
        return self._in_features

    @property
    def out_features(self) -> int:
        """Số đặc trưng đầu ra."""
        return self._out_features

    def forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền xuôi giá trị qua layer dense.

        Lưu lại x để dùng cho backward.

        Args:
            x: Mảng giá trị đầu ra của layer liền trước (hoặc mảng input),
                shape: (N, in_features).

        Returns:
            Mảng giá trị đầu ra sau tính toán, layer liền sau nhận (hoặc xuất output),
                shape: (N, out_features).
        """
        y: NDArray[np.float64] = x @ self.W.data + self.b.data
        self._x = x
        return y

    def backward(self, grad: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền ngược gradient qua layer dense.

        Cộng dồn gradient của tham số vào tensor.grad.
        Không chia kích thước batch, chia ở loss.

        Args:
            grad: Gradient của loss theo đầu ra của layer,
                shape: (N, out_features).

        Returns:
            Gradient của loss theo đầu vào của layer,
                shape: (N, in_features).

        Raises:
            RuntimeError: Khi gọi backward trước forward.
        """
        if self._x is None:
            raise RuntimeError("Lỗi gọi backward trước forward.")
        dL_dW = self._x.T @ grad
        dL_db = grad.sum(axis=0)
        dL_dx: NDArray[np.float64] = grad @ self.W.data.T
        self.W.grad += dL_dW
        self.b.grad += dL_db
        return dL_dx

    def parameters(self) -> list[Tensor]:
        """Trả về các tensor cần học của layer."""
        return [self.W, self.b]


class ReLU(Layer):
    """Layer ReLU biến đổi y = max(0, x).

    Biến đổi từng phần tử và không có tham số cần học.
    """

    def __init__(self) -> None:
        """Khởi tạo layer ReLU, chưa có mask cho đến khi forward."""
        super().__init__()
        self._mask: NDArray[np.bool_] | None = None

    def forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền xuôi giá trị qua layer relu.

        Lưu lại mask các giá trị dương để dùng cho backward.
        Quy ước grad khi x = 0 là 0.

        Args:
            x: Mảng giá trị đầu ra của layer liền trước (hoặc mảng input),
                shape bất kỳ.

        Returns:
            Mảng giá trị đầu ra sau tính toán, layer liền sau nhận (hoặc xuất output),
                cùng shape với x.
        """
        y = np.maximum(x, 0)
        self._mask = x > 0
        return y

    def backward(self, grad: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền ngược gradient qua layer relu.

        Gradient chỉ đi qua các vị trí x dương, còn lại bằng 0.

        Args:
            grad: Gradient của loss theo đầu ra của layer,
                shape bất kỳ.

        Returns:
            Gradient của loss theo đầu vào của layer,
                cùng shape với grad.

        Raises:
            RuntimeError: Khi gọi backward trước forward.
        """
        if self._mask is None:
            raise RuntimeError("Lỗi gọi backward trước forward.")
        return grad * self._mask


class Sigmoid(Layer):
    """Layer Sigmoid biến đổi y = 1 / (1 + exp(-x)).

    Biến đổi từng phần tử và không có tham số cần học.
    """

    def __init__(self) -> None:
        """Khởi tạo layer Sigmoid, chưa có y cho đến khi forward."""
        super().__init__()
        self._y: NDArray[np.float64] | None = None

    def forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền xuôi giá trị qua layer sigmoid.

        Lưu lại kết quả của forward để dùng cho backward.
        Tách riêng hai công thức tuỳ vào dấu của x để tránh tràn số.

        Args:
            x: Mảng giá trị đầu ra của layer liền trước (hoặc mảng input),
                shape bất kỳ.

        Returns:
            Mảng giá trị đầu ra sau tính toán, layer liền sau nhận (hoặc xuất output),
                cùng shape với x.
        """
        mask = x >= 0
        y = np.empty_like(x)
        y[mask] = 1.0 / (1.0 + np.exp(-x[mask]))
        y[~mask] = np.exp(x[~mask]) / (1.0 + np.exp(x[~mask]))
        self._y = y
        return y

    def backward(self, grad: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền ngược gradient qua layer sigmoid.

        Dùng đầu ra y đã lưu, grad * y * (1 - y).

        Args:
            grad: Gradient của loss theo đầu ra của layer,
                shape bất kỳ.

        Returns:
            Gradient của loss theo đầu vào của layer,
                cùng shape với grad.

        Raises:
            RuntimeError: Khi gọi backward trước forward.
        """
        if self._y is None:
            raise RuntimeError("Lỗi gọi backward trước forward.")
        return grad * self._y * (1 - self._y)


class Softmax(Layer):
    """Layer Softmax biến đổi đầu vào thành phân phối xác suất.

    Tính trên từng hàng: y_i = exp(x_i) / sum(exp(x)).
    Không có tham số cần học.
    Không đặt trước CrossEntropy khi train, vì CrossEntropy nhận logits.
    Nguồn: Andrew Ng, Machine Learning Specialization (DeepLearning.AI, Stanford),
    khoá Advanced Learning Algorithms, tuần 2, video "Softmax",
    https://www.coursera.org/learn/advanced-learning-algorithms
    Trừ max để không tràn số theo CS231n, mục Numeric stability,
    https://cs231n.github.io/linear-classify/
    """

    def __init__(self) -> None:
        """Khởi tạo layer softmax, chưa có y cho đến khi forward."""
        super().__init__()
        self._y: NDArray[np.float64] | None = None

    def forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền xuôi giá trị qua layer softmax.

        Lưu lại kết quả của forward để dùng cho backward.
        Xử lý số mũ bằng x_i - max(x) để không tràn số.

        Args:
            x: Mảng giá trị đầu ra của layer liền trước (hoặc mảng input),
                shape: (N, C) với C là số lớp.

        Returns:
            Mảng giá trị đầu ra sau tính toán, layer liền sau nhận (hoặc xuất output),
                cùng shape với x.
        """
        max_x = x.max(axis=1, keepdims=True)
        y = np.exp(x - max_x) / np.sum(np.exp(x - max_x), axis=1, keepdims=True)
        self._y = y
        return y

    def backward(self, grad: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền ngược gradient qua layer softmax.

        Dùng đầu ra y đã lưu, y * (grad - sum(grad * y)).

        Args:
            grad: Gradient của loss theo đầu ra của layer,
                shape: (N, C) với C là số lớp.

        Returns:
            Gradient của loss theo đầu vào của layer,
                cùng shape với grad.

        Raises:
            RuntimeError: Khi gọi backward trước forward.
        """
        if self._y is None:
            raise RuntimeError("Lỗi gọi backward trước forward.")
        mean_grad = np.sum(grad * self._y, axis=1, keepdims=True)
        return self._y * (grad - mean_grad)


class Dropout(Layer):
    """Layer Dropout loại bỏ ngẫu nhiên các neuron với xác suất p.

    Khi train thì tắt ngẫu nhiên và chia cho 1 - p để giữ nguyên giá trị trung bình.
    Khi eval thì không làm gì.
    Nguồn: Srivastava et al. (2014), mục 4 và 10,
    https://jmlr.org/papers/v15/srivastava14a.html
    """

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None) -> None:
        """Khởi tạo layer Dropout với xác suất p.

        Args:
            p: Xác suất loại bỏ neuron, giá trị từ 0 đến dưới 1.
            rng: Bộ sinh số ngẫu nhiên, không truyền vào thì bộ mới không seed.

        Raises:
            ValueError: Nếu p nằm ngoài khoảng [0, 1).
        """
        super().__init__()
        if p < 0 or p >= 1:
            raise ValueError("Xác suất phải nằm trong khoảng [0, 1).")
        self._p = p
        self._mask: NDArray[np.bool_] | None = None
        if rng is None:
            rng = np.random.default_rng()
        self._rng = rng

    @property
    def p(self) -> float:
        """Xác suất loại bỏ neuron."""
        return self._p

    def forward(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền xuôi giá trị qua layer dropout.

        Lưu lại mask các neuron còn lại để dùng cho backward.

        Args:
            x: Mảng giá trị đầu ra của layer liền trước (hoặc mảng input),
                shape bất kỳ.

        Returns:
            Mảng giá trị đầu ra sau tính toán, layer liền sau nhận (hoặc xuất output),
                cùng shape với x.
        """
        if self.training:
            random_mask = self._rng.random(x.shape)
            self._mask = random_mask >= self._p
            return x * self._mask / (1 - self._p)
        return x

    def backward(self, grad: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lan truyền ngược gradient qua layer dropout.

        Gradient chỉ đi qua các neuron được bật, còn lại bằng 0.
        Chỉ dùng sau forward ở chế độ train.

        Args:
            grad: Gradient của loss theo đầu ra của layer,
                shape bất kỳ.

        Returns:
            Gradient của loss theo đầu vào của layer,
                cùng shape với grad.

        Raises:
            RuntimeError: Khi gọi backward trước forward.
        """
        if self._mask is None:
            raise RuntimeError("Lỗi gọi backward trước forward.")
        return grad * self._mask / (1 - self._p)
