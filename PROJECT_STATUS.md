# Trạng thái Dự án (PROJECT_STATUS.md)

Tài liệu này phản ánh trạng thái hiện tại của quá trình phát triển hệ thống giao dịch tự động Multi-Task.

## Mục tiêu hiện tại (Current Objective)
* Xây dựng và đánh giá hiệu quả của các kiến trúc học máy (Deep Learning và Classical ML) trên tập dữ liệu BTC 15m.

## Đã hoàn thành (Completed)
* Thiết lập khung làm việc chung (Shared Backbone + Multi-Task Heads).
* Hỗ trợ 3 kiến trúc Deep Learning: TCN-LSTM, LSTM thuần, TFT.
* Hỗ trợ 3 kiến trúc học máy Tree-based: LightGBM, XGBoost, CatBoost.
* **Mới nhất (20/07/2026)**: Tích hợp thành công thuật toán **SVM (Support Vector Machine)** sử dụng thư viện `scikit-learn` (gồm `SVC` cho tác vụ phân loại xu hướng và `SVR` cho tác vụ hồi quy biên độ rào cản).
* Hoàn thành kiểm thử cục bộ (`test_svm.py`) trên tập dữ liệu thu nhỏ, xác minh toàn bộ pipeline huấn luyện hoạt động chính xác.

## Đang thực hiện (In Progress)
* Tối ưu hóa siêu tham số (Hyperparameter Tuning) cho mô hình SVM và đánh giá hiệu quả thực tế so với TCN-LSTM.

## Nhiệm vụ tiếp theo (Next Tasks)
* Chạy huấn luyện chính thức mô hình SVM trên toàn bộ tập dữ liệu với cấu hình thu nhỏ hoặc tăng tốc phần cứng.
* Cập nhật các chỉ số hiệu năng (Sharpe Ratio, Win Rate) của SVM vào báo cáo đối sánh các mô hình.

## Khó khăn & Rủi ro (Known Issues & Risks)
* **Tốc độ huấn luyện SVM**: SVM có độ phức tạp tính toán phi tuyến tính theo số lượng mẫu ($O(N^2 \sim N^3)$). Việc huấn luyện SVM trên toàn bộ dữ liệu lịch sử BTC 15m (hàng trăm ngàn dòng) có thể cực kỳ chậm và tốn tài nguyên. Khuyến nghị giảm kích thước dữ liệu huấn luyện hoặc chỉ sử dụng SVM cho chế độ `fine_tune` trên dữ liệu ngắn hạn gần nhất.

## Nhật ký thay đổi gần đây (Recent Changes)
* **20/07/2026**: Thêm lớp `SVMModel` vào `tree_models.py`, cập nhật `model_factory.py`, cấu hình YAML và CLI `main.py` để hỗ trợ tích hợp SVM. Chạy kiểm thử thành công và cập nhật đầy đủ các tài liệu hướng dẫn kỹ thuật (tệp README.md).
