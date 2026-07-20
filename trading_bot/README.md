# 🤖 HỆ THỐNG DỰ ĐOÁN ĐẢO CHIỀU BTC — Multi-Task TCN-LSTM

## Kiến trúc tổng quan

Hệ thống sử dụng **Multi-Task Learning (MTL)** với 2 đầu ra song song:

```
Input [B, T=1000, num_features]
        ↓
┌─────────────────────────────────────────────┐
│         SHARED BACKBONE (Dùng chung)         │
│  TCNEncoder → LSTM → last_step [B, 64]       │
└─────────────────────────────────────────────┘
        ↓                           ↓
┌─────────────────┐    ┌─────────────────────┐
│  Direction Head │    │    Barrier Head      │
│  (Classification)│    │    (Regression)      │
│  Linear→BN→ReLU │    │  Linear→ReLU        │
│  Dropout→Linear │    │  Dropout→Linear     │
│  → 3 classes    │    │  → Softplus → 2 vals│
│  (Hold/Long/    │    │  (alpha_up,         │
│   Short)        │    │   alpha_down)       │
└─────────────────┘    └─────────────────────┘
```

## 🤖 Các mô hình hỗ trợ

Hệ thống hỗ trợ 7 loại kiến trúc mô hình học máy:
1. **Deep Learning** (Yêu cầu GPU/CPU, học theo sequence):
   - `tcn_lstm`: Kết hợp TCN (Temporal Convolutional Network) và LSTM (Mặc định).
   - `lstm`: Mô hình LSTM tuần tự thuần túy.
   - `tft`: Mô hình Temporal Fusion Transformer (attention-based).
2. **Machine Learning cổ điển / Tree-based** (Học trên flat features):
   - `lightgbm`: Học máy dạng cây quyết định LightGBM.
   - `xgboost`: Học máy dạng cây quyết định XGBoost.
   - `catboost`: Học máy dạng cây quyết định CatBoost.
   - `svm`: Thuật toán Support Vector Machine (SVC & SVR).

## 📂 Cấu trúc thư mục

```
trading_bot/
├── main.py                          # Entry point — điều phối toàn bộ pipeline
├── requirements.txt                 # Dependencies (PyTorch, scikit-learn, scipy, ...)
├── config/
│   ├── model_config.yaml            # File cấu hình tập trung (tất cả tham số)
│   └── README.md
├── src/
│   ├── domain/
│   │   ├── features/
│   │   │   ├── calculator.py        # Tính chỉ báo kỹ thuật + gắn nhãn + barrier targets
│   │   │   └── README.md
│   │   └── models/
│   │       ├── tcn_lstm.py          # Kiến trúc MultiTaskTCNLSTM (Direction + Barrier Heads)
│   │       ├── loss.py              # MultiTaskTradingLoss (Focal + Huber)
│   │       └── README.md
│   ├── application/
│   │   ├── train_pipeline.py        # Bộ não: 5 chiến lược huấn luyện MTL
│   │   └── README.md
│   └── infrastructure/
│       ├── dataset.py               # TradingDataset (X, y_dir, y_barrier), MonthlyDataSplitter
│       └── README.md
├── logs/                            # File log huấn luyện
├── outputs/                         # File CSV kết quả dự đoán
└── checkpoints/                     # Trọng số mô hình (.pt)
```

## 🚀 Cách chạy

```bash
cd trading_bot
python main.py                                   # Mặc định: model_type="svm", strategy="full_train"
python main.py --model tcn_lstm                  # Thay đổi model huấn luyện
python main.py --model svm --strategy full_train  # Huấn luyện SVM full_train
python main.py --strategy expanding               # Chọn chiến lược khác
python main.py --strategy fine_tune
python main.py --strategy incremental
python main.py --strategy ensemble_multi_regime
```

## 📊 Luồng dữ liệu

1. `main.py` → Đọc `model_config.yaml`
2. `main.py` → Nạp CSV (OHLCV) → `FeatureCalculator.compute()`
3. `FeatureCalculator` → Tính 25+ chỉ báo → Gắn nhãn Direction (0/1/2) → Tính Barrier Targets (alpha_up, alpha_down)
4. `main.py` → Tạo `TrainPipeline` → `pipeline.run()`
5. `TrainPipeline` → Chọn strategy → Tạo DataLoader → Train `MultiTaskTCNLSTM`
6. Training loop: unpack `(X, y_dir, y_barrier)` → `model.forward()` → `MultiTaskTradingLoss`
7. Đánh giá: Classification Report (Direction) + MAE (Barrier)
8. Xuất CSV + lưu checkpoint `.pt`

## ⚙️ Multi-Task Loss

```
total_loss = w_dir × FocalLoss(direction_logits, y_dir)
           + w_bar × HuberLoss(barrier_pred, y_barrier)

FocalLoss = (1-pt)^γ × CE(logits, target) + FN_Penalty
```

| Tham số | Mặc định | Điều chỉnh khi |
|---|---|---|
| `direction_loss_weight` | 1.0 | Tăng nếu muốn ưu tiên phân loại hướng đúng |
| `barrier_loss_weight` | 0.5 | Tăng nếu muốn TP/SL chính xác hơn |
| `gamma` | 2.0 | Tăng nếu model quá tập trung vào mẫu dễ (Hold) |
| `penalty_weight` | 2.0 | Tăng nếu bot vẫn nhát (không chịu trade) |
| `confidence_threshold` | 0.55 | Giảm để bot trade nhiều hơn, tăng để chắc chắn hơn |
