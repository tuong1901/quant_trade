# 📁 src/domain/

Thư mục `domain` chứa **lõi nghiệp vụ** của hệ thống (Core Business Logic) và các quy tắc miền (Domain Rules). 

Theo **Domain-Driven Design (DDD)**:
- Tầng này **KHÔNG** phụ thuộc vào bất kỳ tầng nào khác (không import từ `infrastructure` hay `application`).
- Đây là nơi định nghĩa "Làm thế nào để tính toán đặc trưng tài chính" và "Cấu trúc mạng nơ-ron trông như thế nào".

## Cấu trúc thư mục con

- **`features/`**: Chứa logic tính toán chỉ báo kỹ thuật tài chính và thuật toán gán nhãn cho bộ dữ liệu (Feature Engineering & Labeling).
- **`models/`**: Chứa định nghĩa kiến trúc mạng học sâu (Deep Learning Architecture).

Hai thư mục con này đại diện cho 2 Domain trọng tâm của bài toán: Xử lý dữ liệu tài chính thô thành đặc trưng học máy, và Cấu trúc mô hình học máy.
