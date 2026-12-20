"""Chứa class Dataset để quản lý dữ liệu huấn luyện và sinh mini-batch."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Dataset:
    """Tập dữ liệu gồm ma trận đặc trưng X và nhãn/giá trị đích y.

    Hỗ trợ đọc CSV, chia tập train/test và duyệt theo từng mini-batch.
    """

    def __init__(self, X: ArrayLike, y: ArrayLike) -> None:
        """Khởi tạo và kiểm tra tính hợp lệ của X và y.

        Args:
            X: Mảng đặc trưng đầu vào, shape: (N, d).
            y: Mảng nhãn hoặc giá trị đích, độ dài khớp số mẫu N.

        Raises:
            ValueError: Nếu X không phải mảng 2 chiều hoặc số mẫu của X và y khác nhau.
        """
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.atleast_1d(np.asarray(y))

        if x_arr.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {x_arr.shape}")
        if len(x_arr) != len(y_arr):
            raise ValueError(f"X has {len(x_arr)} rows but y has {len(y_arr)}")

        self._X: NDArray[np.float64] = x_arr
        self._y: NDArray[Any] = y_arr

    @classmethod
    def from_csv(cls, path: str | Path, delimiter: str = ",") -> Dataset:
        """Đọc dữ liệu từ file CSV với cột cuối là nhãn.

        Tự động bỏ qua dòng tiêu đề nếu dòng đầu không thể ép sang số thực.

        Args:
            path: Đường dẫn tới file CSV.
            delimiter: Ký tự phân tách cột, mặc định là dấu phẩy.

        Returns:
            Đối tượng Dataset chứa X và y đã tách.
        """
        file_path = Path(path)
        with file_path.open(encoding="utf-8") as f:
            first_line = f.readline().strip()

        first = first_line.split(delimiter) if first_line else []
        try:
            [float(v) for v in first]
            skip = 0
        except ValueError:
            skip = 1

        table = np.loadtxt(file_path, delimiter=delimiter, skiprows=skip, ndmin=2)
        return cls(table[:, :-1], table[:, -1])

    @property
    def X(self) -> NDArray[np.float64]:
        """Trả về mảng đặc trưng 2 chiều (chỉ đọc).

        Returns:
            Mảng đặc trưng X, shape: (N, d).
        """
        return self._X

    @property
    def y(self) -> NDArray[Any]:
        """Trả về mảng nhãn hoặc giá trị đích (chỉ đọc).

        Returns:
            Mảng đích y, độ dài N.
        """
        return self._y

    def __len__(self) -> int:
        """Trả về số lượng mẫu trong tập dữ liệu.

        Returns:
            Số dòng của X.
        """
        return len(self._X)

    def batches(
        self,
        batch_size: int,
        shuffle: bool = True,
        rng: np.random.Generator | None = None,
    ) -> Iterator[tuple[NDArray[np.float64], NDArray[Any]]]:
        """Sinh lần lượt từng mini-batch theo kích thước cho trước.

        Args:
            batch_size: Số mẫu tối đa trong mỗi batch, phải lớn hơn 0.
            shuffle: Nếu True thì xáo trộn thứ tự mẫu trước khi chia batch.
            rng: Bộ sinh số ngẫu nhiên để tái lập kết quả; nếu None sẽ tự tạo.

        Yields:
            Tuple ``(X_batch, y_batch)`` cho từng lô dữ liệu.

        Raises:
            ValueError: Nếu ``batch_size <= 0``.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        gen = rng if rng is not None else np.random.default_rng()
        idx = gen.permutation(len(self)) if shuffle else np.arange(len(self))

        for start in range(0, len(self), batch_size):
            batch = idx[start : start + batch_size]
            yield self._X[batch], self._y[batch]

    def split(
        self,
        ratio: float,
        rng: np.random.Generator | None = None,
    ) -> tuple[Dataset, Dataset]:
        """Chia dữ liệu thành hai tập train và test.

        Args:
            ratio: Tỷ lệ mẫu dành cho tập test, nằm trong khoảng (0, 1).
            rng: Bộ sinh số ngẫu nhiên để xáo trộn trước khi chia.

        Returns:
            Tuple ``(train_dataset, test_dataset)``.

        Raises:
            ValueError: Nếu ``ratio`` không nằm trong (0, 1) hoặc dữ liệu có ít hơn 2 mẫu.
        """
        if not 0.0 < ratio < 1.0:
            raise ValueError("ratio must be in (0, 1)")
        if len(self) < 2:
            raise ValueError("Dataset must have at least 2 samples to split")

        gen = rng if rng is not None else np.random.default_rng()
        idx = gen.permutation(len(self))
        test_size = min(max(1, int(round(len(self) * ratio))), len(self) - 1)
        cut = len(self) - test_size
        train_idx, test_idx = idx[:cut], idx[cut:]

        cls = type(self)
        return (
            cls(self._X[train_idx], self._y[train_idx]),
            cls(self._X[test_idx], self._y[test_idx]),
        )