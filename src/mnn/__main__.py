"""Điểm chạy của package mnn qua terminal."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from mnn.demo import train_xor


def build_parser() -> argparse.ArgumentParser:
    """Tạo bộ phân tích tham số dòng lệnh."""
    parser = argparse.ArgumentParser(
        prog="python -m mnn",
        description="Mini neural network framework",
    )
    subparsers = parser.add_subparsers(dest="command")
    xor_parser = subparsers.add_parser("xor", help="Huấn luyện và demo bài toán XOR")
    xor_parser.add_argument("--epochs", type=int, default=2000, help="Số epoch (mặc định: 2000)")
    xor_parser.add_argument("--lr", type=float, default=0.5, help="Learning rate (mặc định: 0.5)")
    xor_parser.add_argument("--seed", type=int, default=42, help="Seed tái lập (mặc định: 42)")
    xor_parser.add_argument("--data", default=None, help="Đường dẫn CSV dữ liệu XOR")
    return parser


def demo_xor(args: argparse.Namespace) -> None:
    """Chạy demo XOR và in loss cùng kết quả dự đoán."""
    if args.data is None:
        model, losses = train_xor(epochs=args.epochs, lr=args.lr, seed=args.seed)
    else:
        model, losses = train_xor(
            data_path=args.data,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
        )
    inputs = np.array(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=np.float64,
    )
    probabilities = model.predict(inputs).ravel()

    print("=== XOR demo ===")
    print(f"Initial loss: {losses[0]:.6f}")
    print(f"Final loss:   {losses[-1]:.6f}")
    print("Predictions:")
    for (x1, x2), probability in zip(inputs, probabilities, strict=True):
        label = int(probability >= 0.5)
        print(f"  ({int(x1)}, {int(x2)}) -> {probability:.6f} (class {label})")


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI của package."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        args.command = "xor"
        args.epochs = 2000
        args.lr = 0.5
        args.seed = 42
        args.data = None
    if args.command == "xor":
        demo_xor(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
