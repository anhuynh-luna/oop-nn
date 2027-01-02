"""Các callback theo dõi và điều khiển quá trình huấn luyện."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mnn.protocols import HasParameters


@dataclass(frozen=True, order=True)
class EpochLog:
    """Bản ghi chỉ số của một epoch huấn luyện.

    Attributes:
        epoch: Số thứ tự epoch.
        loss: Giá trị mất mát trung bình của epoch.
        accuracy: Độ chính xác của epoch (``None`` nếu không áp dụng).
    """

    epoch: int
    loss: float
    accuracy: float | None = None


class Callback(ABC):
    """Lớp cơ sở trừu tượng cho các callback (Observer Pattern)."""

    @property
    def should_stop(self) -> bool:
        """Cờ báo hiệu dừng sớm quá trình huấn luyện."""
        return False

    @abstractmethod
    def on_epoch_end(self, model: HasParameters, log: EpochLog) -> None:
        """Xử lý sự kiện sau khi kết thúc một epoch.

        Args:
            model: Mô hình đang được huấn luyện (hiện thực ``HasParameters``).
            log: Chỉ số của epoch vừa hoàn thành.
        """


class History(Callback):
    """Callback lưu lại lịch sử chỉ số qua các epoch."""

    def __init__(self) -> None:
        """Khởi tạo danh sách lưu lịch sử rỗng."""
        self._logs: list[EpochLog] = []

    @property
    def logs(self) -> list[EpochLog]:
        """Danh sách bản ghi các epoch (trả về bản sao)."""
        return list(self._logs)

    def on_epoch_end(self, model: HasParameters, log: EpochLog) -> None:
        """Lưu bản ghi của epoch vừa xong vào lịch sử.

        Args:
            model: Mô hình đang huấn luyện.
            log: Bản ghi chỉ số epoch.
        """
        self._logs.append(log)

    def __repr__(self) -> str:
        """Trả về chuỗi mô tả History."""
        return f"History(epochs={len(self._logs)})"

class EarlyStopping(Callback):
    """Callback dừng sớm khi loss không cải thiện sau ``patience`` epoch."""

    def __init__(self, patience: int = 5) -> None:
        """Khởi tạo EarlyStopping.

        Args:
            patience: Số epoch tối đa chờ loss cải thiện, phải lớn hơn 0.

        Raises:
            ValueError: Nếu ``patience <= 0``.
        """
        if patience <= 0:
            raise ValueError("patience must be > 0")
        self.patience: int = patience
        self._best_loss: float = float("inf")
        self._wait: int = 0
        self._best_weights: list[NDArray[np.float64]] = []

    @property
    def should_stop(self) -> bool:
        """Báo hiệu dừng sớm khi đã chờ đủ ``patience`` epoch."""
        return self._wait >= self.patience

    def on_epoch_end(self, model: HasParameters, log: EpochLog) -> None:
        """Theo dõi loss, sao lưu trọng số tốt nhất và khôi phục khi dừng sớm.

        Args:
            model: Mô hình đang huấn luyện (hiện thực ``HasParameters``).
            log: Chỉ số của epoch vừa kết thúc.
        """
        if log.loss < self._best_loss:
            self._best_loss = log.loss
            self._wait = 0
            self._best_weights = [p.data.copy() for p in model.parameters()]
        else:
            self._wait += 1
            if self.should_stop and self._best_weights:
                for p, best in zip(model.parameters(), self._best_weights, strict=True):
                    p.data[...] = best

    def __repr__(self) -> str:
        """Trả về chuỗi mô tả EarlyStopping."""
        return f"EarlyStopping(patience={self.patience})"

