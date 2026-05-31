# 📁 config/

Thư mục này chứa các tệp cấu hình tập trung cho toàn bộ hệ thống. Theo nguyên lý Clean Architecture, không có bất kỳ tham số nào (hyperparameters, đường dẫn file, cấu trúc mạng) được phép hardcode trong mã nguồn.

## Các file trong thư mục

### `model_config.yaml`
Đây là file cấu hình duy nhất và quan trọng nhất của dự án. 

#### Các thành phần chính (Sections):
1. **`training_strategy`**: Quyết định chiến lược huấn luyện nào sẽ được sử dụng (`expanding`, `fine_tune`, hoặc `ensemble_multi_regime`).
2. **`data`**: Cấu hình đường dẫn dữ liệu đầu vào (`csv_path`), `sequence_length` (độ dài cửa sổ trượt), và cấu hình thời gian huấn luyện nền tảng ban đầu.
3. **`model`**: Cấu hình kiến trúc mạng TCN-LSTM (số features, số class, số layers TCN, số hidden units LSTM, v.v.).
4. **Các khối chiến lược (`expanding`, `fine_tune`, `ensemble`)**: Các tham số hyperparameter riêng biệt cho từng chiến lược (như learning rate, epochs, batch_size, weights).
5. **`labeling`**: Cấu hình thuật toán tìm đỉnh/đáy (số nến nhìn trước/sau).
6. **`system`**: Cấu hình thiết bị tính toán (CPU/GPU) và random seed.

#### Liên kết với các module khác:
- File `main.py` sẽ đọc tệp này đầu tiên và truyền dạng `dict` (`cfg`) cho tất cả các module bên dưới.
- `FeatureCalculator` sử dụng `labeling.order`.
- `TCNLSTMModel` được khởi tạo thông qua hàm `build_model_from_config(cfg)`.
- `TrainPipeline` lấy hyperparameter huấn luyện từ các khối chiến lược.
