from pathlib import Path
from mnn.__main__ import build_parser


def test_build_parser_accepts_xor_options() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["xor", "--epochs", "10", "--lr", "0.25", "--seed", "7", "--data", "data/xor.csv"]
    )

    assert args.command == "xor"
    assert args.epochs == 10
    assert args.lr == 0.25
    assert args.seed == 7
    assert args.data == "data/xor.csv"


def test_build_parser_xor_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["xor"])

    assert args.command == "xor"
    assert args.epochs == 2000
    assert args.lr == 0.5
    assert args.seed == 42
    assert args.data is None