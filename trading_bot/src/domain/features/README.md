# 📁 src/domain/features/

Thư mục này chịu trách nhiệm biến đổi dữ liệu nến thô (OHLCV) thành tập dữ liệu có thể đưa vào mô hình học máy.

## Các file trong thư mục

### `calculator.py`
Chứa class **`FeatureCalculator`**.

#### Các hàm chính:
- **`compute(df_raw)`**: Phương thức công khai duy nhất cần gọi từ bên ngoài. Nó tuần tự thực hiện: Làm sạch dữ liệu → Tính chỉ báo → Gắn nhãn → Xóa hàng NaN.
- **`_clean_dataframe(df_raw)`**: Chuẩn hóa tên cột, parse thời gian, xử lý cột volume.
- **`_compute_technical_indicators(df)`**: Tính toán 25+ features kỹ thuật (RSI, MACD, Bollinger Bands, ATR, v.v.). Hàm này có thể chứa thêm các hàm tính toán phụ trợ nhỏ gọn như `_compute_rsi`, `_compute_atr`.
- **`_label_local_extrema(df)`**: Thuật toán gắn nhãn (Labeling Logic). Sử dụng `scipy.signal.argrelextrema` để tìm các đỉnh/đáy cục bộ dựa trên tham số `order` từ config. Tạo ra cột `target` (0: thường, 1: đáy, 2: đỉnh).
- **`get_feature_columns(df)`**: Tiện ích trả về danh sách các cột là features (loại bỏ cột thời gian và target).

#### Liên kết với các module khác:
- Class này được khởi tạo và sử dụng ngay tại `main.py`.
- Đầu ra của nó là một DataFrame sạch, sẵn sàng truyền vào `TradingDataset` (thuộc tầng `infrastructure`).
