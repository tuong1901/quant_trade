# 📁 src/domain/features/ — Tính toán Đặc trưng & Gắn nhãn

## Mục đích
Xử lý dữ liệu OHLCV thô → tính chỉ báo kỹ thuật → gắn nhãn Direction (Hold/Long/Short) → tính Barrier Targets (alpha_up, alpha_down).

---

## 📄 Danh sách File

### `calculator.py` — FeatureCalculator

| Phương thức | Mục đích | Output |
|---|---|---|
| `__init__()` | Khởi tạo với `labeling_order`, `tp_atr_multiplier`, `sl_atr_multiplier`, `min/max_barrier_pct` | — |
| `compute(df_raw)` | **Pipeline chính**: clean → indicators → labels → barriers → dropna | DataFrame sạch |
| `get_feature_columns(df)` | Trả về danh sách cột feature (loại trừ time, target, barrier_up, barrier_down) | `list[str]` |
| `_clean_dataframe()` | Chuẩn hóa tên cột, parse datetime, ép kiểu số | DataFrame |
| `_compute_technical_indicators()` | Tính các chỉ báo: Supertrend, MACD, BB, MA, ATR và đặc trưng giá (body_size, upper/lower_wick, body_ratio) | DataFrame + cột mới |
| `_compute_supertrend()` | Tính toán Supertrend indicator | Series |
| `_compute_atr()` | ATR (Average True Range) theo Wilder's Smoothing | Series |
| `_label_local_extrema()` | Gắn nhãn Direction bằng `scipy.signal.argrelextrema` | Cột `target` (0/1/2) |
| `_compute_barrier_targets()` | **MỚI** — Tính alpha_up, alpha_down dựa trên ATR chuẩn hóa | Cột `barrier_up`, `barrier_down` |

**Công thức Barrier Targets**:
```
ATR_norm = ATR_14 / close
barrier_up   = clip(tp_atr_multiplier × ATR_norm, min_pct, max_pct)
barrier_down = clip(sl_atr_multiplier × ATR_norm, min_pct, max_pct)
```

**Output columns (cột mới thêm)**:
| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `target` | int (0/1/2) | 0=Hold, 1=Long (đáy cục bộ), 2=Short (đỉnh cục bộ) |
| `barrier_up` | float | alpha_up: chiều rộng TP (% so với giá) |
| `barrier_down` | float | alpha_down: chiều rộng SL (% so với giá) |

---

### `__init__.py`
Export: `FeatureCalculator`

---

## 🔗 Liên kết với các module khác

| Module | Vai trò |
|---|---|
| `config/model_config.yaml` | Cung cấp `labeling.order` và `barrier_label.*` |
| `main.py` | Gọi `FeatureCalculator(...)` và `compute()` |
| `src/infrastructure/dataset.py` | Nhận DataFrame đã xử lý, đọc cột `target`, `barrier_up`, `barrier_down` |
| `src/domain/models/tcn_lstm.py` | Cần `num_features` = `len(get_feature_columns(df))` |
