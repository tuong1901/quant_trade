# 🤖 Trading Bot — Hệ thống Dự đoán Đảo chiều BTC (TCN-LSTM)

## Mục đích dự án

Hệ thống huấn luyện mô hình học sâu lai **TCN-LSTM** (Temporal Convolutional Network + Long Short-Term Memory) để **dự đoán điểm đảo chiều của Bitcoin (BTC)** trên khung thời gian H4 (4 giờ).

Mô hình phân loại từng cây nến thành **3 nhãn**:
- `0` → Nến bình thường, không có tín hiệu rõ ràng
- `1` → **Đáy cục bộ** → tín hiệu xem xét mở lệnh LONG
- `2` → **Đỉnh cục bộ** → tín hiệu xem xét đóng lệnh hoặc mở SHORT

---

## Kiến trúc tổng thể

```
trading_bot/
│
├── config/                         ← Toàn bộ tham số tập trung (YAML)
│   └── model_config.yaml
│
├── src/
│   ├── domain/                     ← Lõi nghiệp vụ (không phụ thuộc framework)
│   │   ├── features/
│   │   │   └── calculator.py       ← 25 chỉ báo kỹ thuật + gắn nhãn 0/1/2
│   │   └── models/
│   │       └── tcn_lstm.py         ← Kiến trúc mạng lai TCN-LSTM (PyTorch)
│   │
│   ├── infrastructure/             ← Tầng hạ tầng, xử lý dữ liệu vật lý
│   │   └── dataset.py              ← Sliding Window Dataset (1000 nến/window)
│   │
│   └── application/                ← Luồng điều khiển pipeline
│       └── train_pipeline.py       ← 3 chiến lược huấn luyện cuốn chiếu
│
├── main.py                         ← Entry point duy nhất
├── requirements.txt
├── checkpoints/                    ← (tự tạo) Trọng số model theo tháng
├── outputs/                        ← (tự tạo) Kết quả dự đoán CSV
└── logs/                           ← (tự tạo) Log huấn luyện
```

> **Nguyên lý thiết kế:** Clean Architecture / Domain-Driven Design (DDD)
> - `domain/` không được import từ `infrastructure/` hay `application/`
> - Tất cả tham số đọc từ `config/model_config.yaml`, không hardcode trong code

---

## Dữ liệu đầu vào

- **File:** `CRYPTO_BTCUSD, 240.csv` (BTC/USD, khung H4)
- **Cột:** `time, open, high, low, close` (không có volume)
- **Khoảng:** 2016-01-01 → hiện tại (~22.000 nến)
- **Cấu hình đường dẫn:** `config/model_config.yaml` → `data.csv_path`

---

## 3 Chiến lược huấn luyện

| Strategy | Mô tả | Khi nào dùng |
|---|---|---|
| `expanding` | Train trên TOÀN BỘ lịch sử, model mới mỗi tháng | Muốn nhận diện cấu trúc thị trường lớn |
| `fine_tune` | Base model → fine-tune 3 tháng gần nhất (lr=0.0001) | Muốn bắt kịp hành vi thị trường hiện tại |
| `ensemble_multi_regime` | Song song 2 model → cộng gộp xác suất | **Tốt nhất** — kết hợp dài hạn + ngắn hạn |

---

## Cách chạy

```bash
# 1. Cài đặt dependencies
pip install -r requirements.txt

# 2. Chạy với chiến lược mặc định trong config
python main.py

# 3. Ghi đè chiến lược từ CLI
python main.py --strategy expanding
python main.py --strategy fine_tune
python main.py --strategy ensemble_multi_regime
```

---

## Kiến trúc mạng TCN-LSTM

```
Input [Batch, 1000 nến, num_features]
    │
    ▼ TCNEncoder (4 TemporalBlocks)
    │   dilation = 1, 2, 4, 8  (lũy thừa 2)
    │   Receptive Field bao phủ toàn bộ 1000 nến
    │   Tính nhân quả: output[t] chỉ nhìn input[0..t]
    │
    ▼ LSTM (hidden=64)
    │   Nắm bắt quan hệ tuyến tính và động lượng ngắn hạn
    │
    ▼ Dropout(0.3) → Linear(64 → 3)
    │
    ▼ Logits [Batch, 3]
         → argmax → nhãn {0, 1, 2}
```

---

## Xử lý mất cân bằng nhãn

Vì nhãn 0 chiếm ~95% dữ liệu, hệ thống tự động tính `class_weights`:

```python
weight[c] = N_total / (3 × count[c])
# → Nhãn 1 (đáy) và 2 (đỉnh) nhận trọng số cao hơn nhiều
criterion = CrossEntropyLoss(weight=class_weights)
```

---

## Output sau khi chạy

| File/Thư mục | Nội dung |
|---|---|
| `logs/training_YYYYMMDD.log` | Log chi tiết toàn bộ quá trình |
| `checkpoints/model_long_term_YYYY-MM.pt` | Trọng số Model A (ensemble) |
| `checkpoints/model_short_term_YYYY-MM.pt` | Trọng số Model B (ensemble) |
| `outputs/results_<strategy>_<ts>.csv` | Bảng dự đoán vs nhãn thực |

---

## Dependencies chính

```
torch >= 2.0.0      # Deep learning framework
pandas >= 2.0.0     # Xử lý dữ liệu
numpy >= 1.24.0     # Tính toán số học
scipy >= 1.10.0     # argrelextrema (gắn nhãn đỉnh/đáy)
pyyaml >= 6.0       # Đọc file config YAML
```
