# src/domain/models/ — Model Zoo

Chứa tất cả các kiến trúc model cho hệ thống Multi-Task Trading.

---

## Danh sách Models

| File | Class | Loại | Mô tả |
|------|-------|-------|--------|
| `tcn_lstm.py` | `MultiTaskTCNLSTM` | Deep Learning | TCN + LSTM với Direction + Barrier Head |
| `lstm_model.py` | `StandaloneLSTM` | Deep Learning | LSTM thuần với Direction + Barrier Head |
| `tft_model.py` | `TemporalFusionTransformer` | Deep Learning | TFT với Variable Selection + Self-Attention |
| `tree_models.py` | `LightGBMModel`, `XGBoostModel`, `CatBoostModel`, `SVMModel` | Tree-based / ML cổ điển | Boosting & SVM models với Multi-Task API |
| `model_factory.py` | `build_model()` | Factory | Tạo model từ `model_type` trong config |
| `loss.py` | `MultiTaskTradingLoss` | Loss | Focal + Penalty + Huber Loss cho DL models |

---

## Cách chọn model

Trong `config/model_config.yaml`:
```yaml
model_type: "tcn_lstm"   # hoac: lstm | tft | lightgbm | xgboost | catboost | svm
```

---

## API thống nhất

### Deep Learning Models (tcn_lstm, lstm, tft)
```python
model = build_model(cfg, num_features)  # returns nn.Module
model.to(device)
output = model(x)          # x: [B, T, F]
# output: {'direction_logits': [B,3], 'barrier_pred': [B,2]}
```

### Tree-based / SVM Models (lightgbm, xgboost, catboost, svm)
```python
model = build_model(cfg, num_features)  # returns BaseTreeModel
model.fit(X_flat, y_dir, y_bar)        # X_flat: [N, seq*F]
dir_preds, bar_preds = model.predict(X_val)
model.save("checkpoints/lgb.pkl")
```

---

## Hàm quan trọng

| Hàm | File | Mô tả |
|-----|------|--------|
| `build_model(cfg, num_features)` | `model_factory.py` | Factory chính — dùng trong pipeline |
| `is_deep_learning_model(cfg)` | `model_factory.py` | Kiểm tra Deep Learning? |
| `is_tree_model(cfg)` | `model_factory.py` | Kiểm tra Tree-based/SVM/cổ điển? |
| `prepare_flat_features(df, ...)` | `tree_models.py` | Tạo flat 2D input cho Tree/SVM models |
| `build_lstm_from_config(cfg, n)` | `lstm_model.py` | Tạo StandaloneLSTM từ config |
| `build_tft_from_config(cfg, n)` | `tft_model.py` | Tạo TFT từ config |
| `build_model_from_config(cfg, n)` | `tcn_lstm.py` | Tạo TCN-LSTM từ config |

---

## Lien ket

| Module | Vai tro |
|--------|---------|
| `config/model_config.yaml` | Cau hinh toan bo model |
| `src/application/train_pipeline.py` | Dung ModelFactory de chon va train |
| `src/infrastructure/dataset.py` | DataLoader cho DL models |
| `src/domain/models/tree_models.py` | prepare_flat_features cho Tree models |
