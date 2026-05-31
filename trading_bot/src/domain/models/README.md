# 📁 src/domain/models/

Thư mục này chứa định nghĩa toán học và cấu trúc của mạng nơ-ron nhân tạo bằng PyTorch.

## Các file trong thư mục

### `tcn_lstm.py`
Chứa các class định nghĩa mạng lai TCN-LSTM.

#### Các class & hàm chính:
- **`Chomp1d`**: Hàm cắt (trim) tensor đầu ra để đảm bảo tính **Nhân quả (Causal)**. Nó loại bỏ các padding dư thừa ở cuối chuỗi thời gian, giúp mô hình không "nhìn thấy" dữ liệu tương lai.
- **`TemporalBlock`**: Một khối xây dựng cơ bản của TCN, bao gồm 2 lớp tích chập giãn nở (Dilated Causal Convolutions) kết hợp kết nối dư (Residual connection).
- **`TCNEncoder`**: Xếp chồng nhiều `TemporalBlock` với hệ số giãn nở (dilation) tăng dần theo lũy thừa 2 (1, 2, 4, 8...). Mục đích là tăng Vùng nhìn (Receptive Field) bao phủ trọn vẹn cửa sổ dữ liệu (ví dụ 1000 nến).
- **`TCNLSTMModel`**: Lớp mô hình chính, kết nối `TCNEncoder` → `LSTM` → `Dropout` → `Linear`. Nó có hàm `forward` để trả về Logits và hàm `predict_proba` để trả về xác suất (Softmax).
- **`build_model_from_config(cfg, num_features)`**: Factory function (Hàm nhà máy). Đọc cấu hình từ YAML dict và tự động khởi tạo kiến trúc mạng phù hợp mà không cần gọi trực tiếp hàm tạo.

#### Liên kết với các module khác:
- Được gọi trực tiếp bởi `train_pipeline.py` (tầng `application`) để khởi tạo mô hình trước khi huấn luyện hoặc dự đoán.
