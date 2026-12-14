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

```bash
python -m mnn
```

## Kiểm tra

```bash
ruff check .
mypy --strict src
pytest --cov=src --cov-report=term-missing
```