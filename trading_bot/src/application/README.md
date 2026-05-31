# 📁 src/application/

Tầng **Ứng dụng (Application)** đóng vai trò như "Nhạc trưởng" (Orchestrator). Nó kết nối Tầng Lõi (`domain`) và Tầng Hạ tầng (`infrastructure`) để thực thi một Luồng quy trình nghiệp vụ cụ thể (Use Cases/Pipelines).

## Các file trong thư mục

### `train_pipeline.py`
Chứa class **`TrainPipeline`** - Bộ não điều khiển quá trình huấn luyện theo thời gian.

#### Các hàm chính:
- **`run()`**: Điểm khởi chạy của Pipeline, đọc cấu hình và rẽ nhánh sang 1 trong 3 chiến lược huấn luyện.
- **`_run_expanding()`**: Thực thi chiến lược cửa sổ mở rộng. Dữ liệu huấn luyện ngày càng to ra. Mô hình được reset lại từ đầu mỗi tháng.
- **`_run_fine_tune()`**: Thực thi chiến lược học kế thừa. Mô hình nạp lại trọng số của tháng cũ, và chỉ "fine-tune" nhẹ (tốc độ học cực nhỏ) trên dữ liệu 3 tháng gần nhất để thích nghi với hành vi giá mới.
- **`_run_ensemble()`**: Kết hợp cả 2 chiến lược trên, chạy song song 2 mô hình và dùng hàm `_ensemble_predict()` để cộng gộp điểm xác suất biểu quyết (Soft Voting).
- **`_train_model()`**: Hàm chạy vòng lặp huấn luyện chuẩn PyTorch (tính Loss, Backward, Optimizer step). Có xử lý Class Weights để bù đắp sự mất cân bằng dữ liệu.
- **`_predict()`**: Chạy vòng lặp kiểm thử (Inference) và lưu kết quả.

#### Liên kết với các module khác:
- Được gọi bởi `main.py` sau khi dữ liệu đã sẵn sàng.
- Sử dụng `MonthlyDataSplitter` và `create_dataloader` từ `infrastructure` để lấy dữ liệu.
- Sử dụng `build_model_from_config` và `TCNLSTMModel` từ `domain/models` để huấn luyện.
