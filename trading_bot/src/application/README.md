# 📁 src/application/ — Pipeline Huấn luyện

## Mục đích
Điều phối toàn bộ quy trình huấn luyện Multi-Task Learning: chọn chiến lược, tạo DataLoader, train model, đánh giá kết quả.

---

## 📄 Danh sách File

### `train_pipeline.py` — TrainPipeline

| Phương thức | Mục đích | Ghi chú |
|---|---|---|
| `__init__()` | Khởi tạo pipeline: đọc config, tạo `MonthlyDataSplitter`, xác định strategy | — |
| `run()` | **Điều phối chính** — gọi chiến lược phù hợp | Trả về `List[Dict]` |
| `_run_full_dataset()` | Chế độ 5: Train toàn bộ + Early Stopping + Validation | Split theo thời gian |
| `_run_incremental_monthly()` | Chế độ 4: Train base → 1 epoch/tháng incremental | Tránh catastrophic forgetting |
| `_run_expanding()` | Chế độ 1: Expanding Window Walk-forward | Train mở rộng dần |
| `_run_fine_tune()` | Chế độ 2: Base model + Fine-tune N tháng gần nhất | LR thấp khi fine-tune |
| `_run_ensemble()` | Chế độ 3: Kết hợp Expanding + Fine-tune (voting + barrier avg) | Trọng số từ config |
| `_train_model()` | Huấn luyện với `MultiTaskTradingLoss` | Log: total, dir, bar loss |
| `_train_model_with_validation()` | Huấn luyện + Early Stopping | Dùng cho `full_train` |
| `_predict()` | Dự đoán + đánh giá Direction (F1) + Barrier (MAE) | In Classification Report |

**Batch format** (từ DataLoader):
```python
for batch_x, batch_y_dir, batch_y_barrier in train_loader:
    # batch_x:          [B, seq_len, num_features]
    # batch_y_dir:       [B]        — nhãn direction (0/1/2)
    # batch_y_barrier:   [B, 2]     — [alpha_up, alpha_down]
```

**Metrics báo cáo**:
- Direction: Precision, Recall, F1, Confusion Matrix (sklearn)
- Barrier: MAE cho alpha_up và alpha_down

---

### `__init__.py`
Export: `TrainPipeline`

---

## 🔗 Liên kết với các module khác

| Module | Vai trò |
|---|---|
| `src/domain/models/tcn_lstm.py` | `build_model_from_config()` → tạo `MultiTaskTCNLSTM` |
| `src/domain/models/loss.py` | `MultiTaskTradingLoss.from_config()` → hàm loss kết hợp |
| `src/infrastructure/dataset.py` | `create_dataloader()` → batch `(X, y_dir, y_barrier)` |
| `config/model_config.yaml` | Tất cả tham số huấn luyện, strategy, loss weights |
| `main.py` | Gọi `TrainPipeline(cfg, df, features, device).run()` |
