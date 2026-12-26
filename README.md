# Mini neural network framework

Đồ án môn Phương pháp lập trình hướng đối tượng, HK1 2026-2027

## Thành viên

| MSSV | Họ tên |
|---|---|
|25122057|Phạm Nguyễn Quốc Vinh|
|25122058|Huỳnh Tường Ân|
|25122059|Lê Tuấn Anh|

## Cài đặt

Yêu cầu Python 3.13

```bash
python3.13 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Chạy

Chạy demo XOR mặc định:

```bash
python -m mnn
```

Hoặc chọn rõ subcommand và các tham số huấn luyện:

```bash
python -m mnn xor --epochs 2000 --lr 0.5 --seed 42
```

Có thể dùng dữ liệu CSV XOR khác bằng tham số `--data`:

```bash
python -m mnn xor --data data/xor.csv --epochs 2000 --lr 0.5 --seed 42
```

Xem tất cả tùy chọn:

```bash
python -m mnn --help
python -m mnn xor --help
```

## Kiểm tra

```bash
ruff check .
mypy --strict src
pytest --cov=src --cov-report=term-missing
```