# 📁 src/domain/models/ — Kiến trúc Mô hình & Hàm Loss

## Mục đích
Chứa kiến trúc mạng neural (Multi-Task TCN-LSTM) và hàm mất mát kết hợp cho bài toán dự đoán đảo chiều BTC.

---

## 📄 Danh sách File

### `tcn_lstm.py` — Kiến trúc Multi-Task TCN-LSTM

**Kiến trúc**: Shared Backbone (TCN + LSTM) → 2 Task Heads

| Class / Hàm | Mục đích | Liên kết |
|---|---|---|
| `Chomp1d` | Cắt padding cuối chuỗi để đảm bảo tính nhân quả (causal) | Dùng trong `TemporalBlock` |
| `TemporalBlock` | Khối TCN: 2 lớp Conv1d giãn nở + kết nối dư (Residual) | Xếp chồng trong `TCNEncoder` |
| `TCNEncoder` | Mạng TCN đầy đủ — Shared Backbone phần 1 | Trích xuất đặc trưng cục bộ → LSTM |
| `MultiTaskTCNLSTM` | **Model chính** — MTL với Direction Head & Barrier Head | Nhận config từ `model_config.yaml` |
| `build_model_from_config()` | Factory: tạo model từ dict config YAML | Gọi bởi `train_pipeline.py` |
| `TCNLSTMModel` | Alias tương thích ngược = `MultiTaskTCNLSTM` | Dùng khi code cũ import tên cũ |

**Forward Output** (`MultiTaskTCNLSTM.forward()`):
```python
{
    'direction_logits': Tensor [B, 3],   # 0=Hold, 1=Long, 2=Short (chưa Softmax)
    'barrier_pred':     Tensor [B, 2],   # [alpha_up, alpha_down] (đã Softplus, >0)
}
```

**Mapping lệnh thực tế** (`predict_signal()`):
- `direction=1` + `confidence ≥ threshold` → **LONG**: TP = price*(1+α_up), SL = price*(1-α_down)
- `direction=2` + `confidence ≥ threshold` → **SHORT**: TP = price*(1-α_up), SL = price*(1+α_down)
- Còn lại → **HOLD**: không vào lệnh

---

### `loss.py` — Hàm Mất Mát Multi-Task

| Class / Hàm | Mục đích | Liên kết |
|---|---|---|
| `TradingObjectiveLoss` | Focal Loss + False Negative Penalty cho Direction Head | Dùng trong `MultiTaskTradingLoss` |
| `MultiTaskTradingLoss` | **Loss chính** — kết hợp Direction Loss + Barrier Loss (Huber) | Gọi bởi `train_pipeline.py` |
| `MultiTaskTradingLoss.from_config()` | Classmethod: khởi tạo từ dict config | Đọc `loss_function.*` và `multi_task.*` |

**Công thức tổng hợp**:
```
total_loss = w_dir × (Focal + FN_Penalty) + w_bar × HuberLoss(barrier_pred, barrier_target)
```

---

### `__init__.py`
Export: `MultiTaskTCNLSTM`, `build_model_from_config`

---

## 🔗 Liên kết với các module khác

| Module | Vai trò |
|---|---|
| `config/model_config.yaml` | Cung cấp tham số kiến trúc (TCN channels, LSTM hidden, head dims) |
| `src/domain/features/calculator.py` | Cung cấp `num_features` (số cột đặc trưng đầu vào) |
| `src/infrastructure/dataset.py` | Cung cấp batch `(X, y_dir, y_barrier)` cho training |
| `src/application/train_pipeline.py` | Gọi `build_model_from_config()` và `MultiTaskTradingLoss` |
