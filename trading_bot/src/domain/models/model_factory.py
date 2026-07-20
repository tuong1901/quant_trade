"""
=============================================================
MODULE: src/domain/models/model_factory.py
MỤC ĐÍCH: Factory tạo model theo cấu hình model_type trong config
=============================================================

CÁCH DÙNG:
    from src.domain.models.model_factory import build_model, is_deep_learning_model

    model = build_model(cfg, num_features)
    if is_deep_learning_model(cfg):
        model.to(device)

DANH SÁCH MODEL HỖ TRỢ:
    "tcn_lstm"  → MultiTaskTCNLSTM   (PyTorch — Deep Learning)
    "lstm"      → StandaloneLSTM     (PyTorch — Deep Learning)
    "tft"       → TemporalFusionTransformer (PyTorch — Deep Learning)
    "lightgbm"  → LightGBMModel      (Sklearn API — Tree-based)
    "xgboost"   → XGBoostModel       (Sklearn API — Tree-based)
    "catboost"  → CatBoostModel       (Sklearn API — Tree-based)
"""

import logging

logger = logging.getLogger(__name__)

# Danh sách model deep learning (cần DataLoader, GPU, backward pass)
DEEP_LEARNING_MODELS = {"tcn_lstm", "lstm", "tft"}

# Danh sách model tree-based/cổ điển (fit/predict API, không cần GPU)
TREE_MODELS = {"lightgbm", "xgboost", "catboost", "svm"}


def get_model_type(cfg: dict) -> str:
    """Lấy model_type từ config (mặc định tcn_lstm)."""
    return cfg.get('model_type', 'tcn_lstm').lower().strip()


def is_deep_learning_model(cfg: dict) -> bool:
    """Kiểm tra xem model được chọn có phải Deep Learning không."""
    return get_model_type(cfg) in DEEP_LEARNING_MODELS


def is_tree_model(cfg: dict) -> bool:
    """Kiểm tra xem model được chọn có phải Tree-based/cổ điển không."""
    return get_model_type(cfg) in TREE_MODELS


def build_model(cfg: dict, num_features: int):
    """
    Factory function tạo model theo config['model_type'].

    Tham số:
        cfg          : dict — toàn bộ config từ model_config.yaml
        num_features : int  — số đặc trưng đầu vào (từ FeatureCalculator)

    Trả về:
        - Deep Learning: nn.Module object (PyTorch)
        - Tree-based/SVM: BaseTreeModel object (sklearn-like API)
    """
    model_type = get_model_type(cfg)
    logger.info(f"ModelFactory: tạo model '{model_type}' với {num_features} features")

    if model_type == 'tcn_lstm':
        from src.domain.models.tcn_lstm import build_model_from_config
        return build_model_from_config(cfg, num_features)

    elif model_type == 'lstm':
        from src.domain.models.lstm_model import build_lstm_from_config
        return build_lstm_from_config(cfg, num_features)

    elif model_type == 'tft':
        from src.domain.models.tft_model import build_tft_from_config
        return build_tft_from_config(cfg, num_features)

    elif model_type == 'lightgbm':
        from src.domain.models.tree_models import LightGBMModel
        return LightGBMModel(cfg)

    elif model_type == 'xgboost':
        from src.domain.models.tree_models import XGBoostModel
        return XGBoostModel(cfg)

    elif model_type == 'catboost':
        from src.domain.models.tree_models import CatBoostModel
        return CatBoostModel(cfg)

    elif model_type == 'svm':
        from src.domain.models.tree_models import SVMModel
        return SVMModel(cfg)

    else:
        valid = list(DEEP_LEARNING_MODELS | TREE_MODELS)
        raise ValueError(
            f"model_type '{model_type}' không hợp lệ. "
            f"Các lựa chọn hợp lệ: {valid}"
        )
