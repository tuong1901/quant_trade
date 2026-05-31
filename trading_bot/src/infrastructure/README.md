# 📁 src/infrastructure/

Tầng **Hạ tầng (Infrastructure)** xử lý các vấn đề liên quan đến định dạng dữ liệu vật lý, giao tiếp I/O, và cơ sở dữ liệu. Trong dự án này, nó chịu trách nhiệm biến DataFrame thành các batch dữ liệu tensor chuẩn của PyTorch.

## Các file trong thư mục

### `dataset.py`
Quản lý việc băm (split) và định dạng dữ liệu nến thành các mẫu học máy (samples).

#### Các class & hàm chính:
- **`TradingDataset(torch.utils.data.Dataset)`**: Nhận vào một DataFrame và trượt một "cửa sổ" (ví dụ dài 1000 nến) từ trên xuống dưới. Mỗi cửa sổ trượt ra 1 mẫu: `X` là ma trận [1000, features], `y` là nhãn của cây nến cuối cùng. Cung cấp hàm `get_class_weights()` để tính trọng số cân bằng lớp (do nhãn đáy/đỉnh rất hiếm).
- **`MonthlyDataSplitter`**: Tiện ích cắt DataFrame theo tháng. Cung cấp 2 hàm: `get_expanding_split` (dùng cho chiến lược mở rộng) và `get_finetune_split` (dùng cho chiến lược kế thừa ngắn hạn). Hỗ trợ trực tiếp cho cơ chế huấn luyện cuốn chiếu (Walk-forward).
- **`create_dataloader(df, ...)`**: Factory function bọc `TradingDataset` vào trong `torch.utils.data.DataLoader` để hỗ trợ batching và multiprocessing.

#### Liên kết với các module khác:
- Tầng `application` (`train_pipeline.py`) sẽ gọi các hàm trong đây để chuẩn bị dữ liệu train/test trước mỗi chu kỳ huấn luyện.
