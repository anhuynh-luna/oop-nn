from collections.abc import Callable

import numpy as np


def numerical_grad(f: Callable[[], float], arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    # Nguồn: CS231n, mục Gradient checks, https://cs231n.github.io/neural-networks-3/
    grad = np.zeros_like(arr)
    for i in np.ndindex(arr.shape):
        original = arr[i]
        arr[i] = original + eps
        loss_plus = f()
        arr[i] = original - eps
        loss_minus = f()
        arr[i] = original
        grad[i] = (loss_plus - loss_minus) / (2 * eps)
    return grad
