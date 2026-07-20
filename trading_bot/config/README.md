# 📁 config/ — Cấu hình Tập trung

## Mục đích
Chứa file cấu hình YAML duy nhất cho toàn bộ hệ thống. Mọi tham số đều được đọc từ đây — không hardcode trong mã nguồn.

---

## 📄 Danh sách File

### `model_config.yaml` — File cấu hình tập trung

| Section | Mục đích | Đọc bởi |
|---|---|---|
| `training_strategy` | Chọn chiến lược huấn luyện (1 trong 5) | `train_pipeline.py` |
| `data.*` | Đường dẫn CSV, sequence_length, base_train_months | `main.py`, `dataset.py` |
| `loss_function.*` | Gamma (Focal Loss), penalty_weight (FN Penalty) | `loss.py` |
| `multi_task.*` | **MỚI** — Trọng số Direction/Barrier loss, confidence threshold | `loss.py`, `tcn_lstm.py` |
| `barrier_label.*` | **MỚI** — TP/SL ATR multipliers, min/max barrier %, holding period | `calculator.py` |
| `model.tcn.*` | Số kênh TCN, kernel_size, dropout | `tcn_lstm.py` |
| `model.lstm.*` | Hidden dim, num_layers LSTM | `tcn_lstm.py` |
| `model.direction_head.*` | **MỚI** — Hidden dim, dropout cho Direction Head | `tcn_lstm.py` |
| `model.barrier_head.*` | **MỚI** — Hidden dim, dropout cho Barrier Head | `tcn_lstm.py` |
| `expanding.*` | Tham số Chế độ 1 (Expanding Window) | `train_pipeline.py` |
| `incremental.*` | Tham số Chế độ 4 (1 epoch/tháng) | `train_pipeline.py` |
| `full_train.*` | Tham số Chế độ 5 (Early Stopping) | `train_pipeline.py` |
| `fine_tune.*` | Tham số Chế độ 2 (Fine-tuning) | `train_pipeline.py` |
| `ensemble.*` | Tham số Chế độ 3 (Ensemble voting) | `train_pipeline.py` |
| `svm.*` | Tham số SVM (sequence_length_tree, C, kernel, gamma, epsilon, probability) | `tree_models.py`, `model_factory.py` |
| `labeling.*` | Order cho local extrema labeling | `calculator.py` |
| `system.*` | Device, random_seed, num_workers, verbose | `main.py` |

---

## 🔗 Liên kết

- Đọc bởi `main.py` → `load_config()` → truyền `cfg` dict xuống tất cả module
- Tất cả module nhận `cfg: dict` làm tham số và đọc section tương ứng
