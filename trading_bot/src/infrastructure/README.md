# 📁 src/infrastructure/ — Dataset & DataLoader

## Mục đích
Chuyển đổi DataFrame đã xử lý thành PyTorch Dataset (cửa sổ trượt) phục vụ huấn luyện Multi-Task.

---

## 📄 Danh sách File

### `dataset.py` — TradingDataset, MonthlyDataSplitter, create_dataloader

| Class / Hàm | Mục đích | Output |
|---|---|---|
| `TradingDataset` | PyTorch Dataset — cửa sổ trượt cho MTL | `(X, y_dir, y_barrier)` |
| `TradingDataset.__getitem__()` | Trả về **3 phần tử** cho Multi-Task Learning | Xem bảng bên dưới |
| `TradingDataset.get_class_weights()` | Tính trọng số lớp (inverse frequency) cho xử lý imbalance | `Tensor [3]` |
| `MonthlyDataSplitter` | Tách dữ liệu theo tháng cho Walk-forward | `(df_train, df_test)` |
| `MonthlyDataSplitter.get_expanding_split()` | Expanding Window: train = tất cả trước, test = tháng hiện tại | Tuple 2 DF |
| `MonthlyDataSplitter.get_finetune_split()` | Fine-tune: base + finetune + test | Tuple 3 DF |
| `MonthlyDataSplitter.get_predict_periods()` | Danh sách tháng có thể dự đoán | `list[Period]` |
| `create_dataloader()` | Factory: tạo DataLoader + class_weights | `(DataLoader, Tensor)` |

**Format output `__getitem__()`**:
| Phần tử | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| `X` | FloatTensor | `[seq_len, num_features]` | Ma trận đặc trưng 1000 nến |
| `y_dir` | LongTensor | `[]` (scalar) | 0=Hold, 1=Long, 2=Short |
| `y_barrier` | FloatTensor | `[2]` | `[alpha_up, alpha_down]` |

**Tương thích ngược**: Nếu DataFrame không có cột `barrier_up`/`barrier_down`, `y_barrier` sẽ là zeros.

---

### `__init__.py`
Export: `TradingDataset`, `MonthlyDataSplitter`, `create_dataloader`

---

## 🔗 Liên kết với các module khác

| Module | Vai trò |
|---|---|
| `src/domain/features/calculator.py` | Cung cấp DataFrame với cột `target`, `barrier_up`, `barrier_down` |
| `src/application/train_pipeline.py` | Gọi `create_dataloader()`, unpack batch `(X, y_dir, y_barrier)` |
| `src/domain/models/loss.py` | Nhận `class_weights` từ `get_class_weights()` |
| `config/model_config.yaml` | Cung cấp `sequence_length`, `batch_size`, `num_workers` |
