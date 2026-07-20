"""
=============================================================
MODULE: src/domain/models/tree_models.py
MỤC ĐÍCH: Wrapper cho LightGBM, XGBoost, CatBoost
=============================================================

THIẾT KẾ:
    - Mỗi model gồm 3 sub-model:
        1. direction_clf:  phân loại 3 lớp (Hold/Long/Short)
        2. barrier_up_reg: hồi quy alpha_up  (Take Profit)
        3. barrier_down_reg: hồi quy alpha_down (Stop Loss)
    - Input: X_2d [N, seq_len * num_features] — flatten sequence
    - Giao diện thống nhất: fit(X, y_dir, y_bar) / predict(X)

LƯU Ý:
    - Tree-based models không học theo sequence natively.
    - Cách tiếp cận: Flatten cửa sổ [seq_len, features] thành vector [seq_len * features].
    - Với dữ liệu tài chính, thường dùng seq_len nhỏ hơn (~50-100) để tránh bùng nổ số chiều.
    - Cấu hình seq_len tách biệt cho tree models trong config.
"""

import logging
import os
import pickle
import numpy as np
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  BASE CLASS                                                           #
# ------------------------------------------------------------------ #

class BaseTreeModel:
    """
    Base class cho tất cả tree-based models.
    Cung cấp giao diện fit/predict thống nhất.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.direction_clf = None
        self.barrier_up_reg = None
        self.barrier_down_reg = None
        self.model_name = "BaseTreeModel"

    def _build_models(self):
        """Khởi tạo sub-models — override trong subclass."""
        raise NotImplementedError

    def fit(
        self,
        X: np.ndarray,      # [N, num_flat_features]
        y_dir: np.ndarray,  # [N] int
        y_bar: np.ndarray,  # [N, 2] float
    ) -> None:
        """Huấn luyện 3 sub-models song song."""
        logger.info(f"[{self.model_name}] Huấn luyện Direction Classifier (N={len(X)})...")
        self.direction_clf.fit(X, y_dir)

        logger.info(f"[{self.model_name}] Huấn luyện Barrier-Up Regressor...")
        self.barrier_up_reg.fit(X, y_bar[:, 0])

        logger.info(f"[{self.model_name}] Huấn luyện Barrier-Down Regressor...")
        self.barrier_down_reg.fit(X, y_bar[:, 1])

        logger.info(f"[{self.model_name}] Huấn luyện hoàn tất.")

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Dự đoán direction và barrier.

        Trả về:
            direction_preds : np.ndarray [N] int
            barrier_preds   : np.ndarray [N, 2] float
        """
        direction_preds = self.direction_clf.predict(X)
        bar_up = self.barrier_up_reg.predict(X)
        bar_down = self.barrier_down_reg.predict(X)
        barrier_preds = np.stack([bar_up, bar_down], axis=1)
        return direction_preds, barrier_preds

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Xác suất phân loại — [N, 3]."""
        return self.direction_clf.predict_proba(X)

    def save(self, path: str) -> None:
        """Lưu model ra file .pkl"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'direction_clf': self.direction_clf,
                'barrier_up_reg': self.barrier_up_reg,
                'barrier_down_reg': self.barrier_down_reg,
            }, f)
        logger.info(f"[{self.model_name}] Đã lưu model: {path}")

    def load(self, path: str) -> None:
        """Tải model từ file .pkl"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.direction_clf = data['direction_clf']
        self.barrier_up_reg = data['barrier_up_reg']
        self.barrier_down_reg = data['barrier_down_reg']
        logger.info(f"[{self.model_name}] Đã tải model: {path}")


# ------------------------------------------------------------------ #
#  LIGHTGBM MODEL                                                       #
# ------------------------------------------------------------------ #

class LightGBMModel(BaseTreeModel):
    """
    Wrapper cho LightGBM với Multi-Task (Direction + Barrier).

    Cấu hình từ config['lightgbm']:
        n_estimators   : số cây
        learning_rate  : tốc độ học
        max_depth      : độ sâu tối đa
        num_leaves     : số lá tối đa
        min_child_samples: số mẫu tối thiểu tại lá
        subsample      : tỷ lệ lấy mẫu hàng
        colsample_bytree: tỷ lệ lấy mẫu cột
        n_jobs         : số CPU cores
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.model_name = "LightGBM"
        self._build_models()

    def _build_models(self):
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError(
                "LightGBM chưa được cài. Chạy: pip install lightgbm"
            )
        lgb_cfg = self.cfg.get('lightgbm', {})
        common_params = dict(
            n_estimators=lgb_cfg.get('n_estimators', 500),
            learning_rate=lgb_cfg.get('learning_rate', 0.05),
            max_depth=lgb_cfg.get('max_depth', 6),
            num_leaves=lgb_cfg.get('num_leaves', 63),
            min_child_samples=lgb_cfg.get('min_child_samples', 20),
            subsample=lgb_cfg.get('subsample', 0.8),
            colsample_bytree=lgb_cfg.get('colsample_bytree', 0.8),
            n_jobs=lgb_cfg.get('n_jobs', -1),
            random_state=42,
            verbose=-1,
        )
        self.direction_clf = lgb.LGBMClassifier(
            objective='multiclass',
            num_class=3,
            class_weight='balanced',
            **common_params,
        )
        self.barrier_up_reg = lgb.LGBMRegressor(
            objective='regression',
            **common_params,
        )
        self.barrier_down_reg = lgb.LGBMRegressor(
            objective='regression',
            **common_params,
        )
        logger.info(f"LightGBM khởi tạo: n_estimators={common_params['n_estimators']}")


# ------------------------------------------------------------------ #
#  XGBOOST MODEL                                                        #
# ------------------------------------------------------------------ #

class XGBoostModel(BaseTreeModel):
    """
    Wrapper cho XGBoost với Multi-Task (Direction + Barrier).

    Cấu hình từ config['xgboost']:
        n_estimators   : số cây
        learning_rate  : tốc độ học (eta)
        max_depth      : độ sâu tối đa
        subsample      : tỷ lệ lấy mẫu hàng
        colsample_bytree: tỷ lệ lấy mẫu cột
        gamma          : độ phạt tách nút
        reg_alpha      : L1 regularization
        reg_lambda     : L2 regularization
        tree_method    : "hist" hoặc "gpu_hist" nếu có GPU
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.model_name = "XGBoost"
        self._build_models()

    def _build_models(self):
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError(
                "XGBoost chưa được cài. Chạy: pip install xgboost"
            )
        xgb_cfg = self.cfg.get('xgboost', {})
        common_params = dict(
            n_estimators=xgb_cfg.get('n_estimators', 500),
            learning_rate=xgb_cfg.get('learning_rate', 0.05),
            max_depth=xgb_cfg.get('max_depth', 6),
            subsample=xgb_cfg.get('subsample', 0.8),
            colsample_bytree=xgb_cfg.get('colsample_bytree', 0.8),
            gamma=xgb_cfg.get('gamma', 0.1),
            reg_alpha=xgb_cfg.get('reg_alpha', 0.1),
            reg_lambda=xgb_cfg.get('reg_lambda', 1.0),
            tree_method=xgb_cfg.get('tree_method', 'hist'),
            n_jobs=xgb_cfg.get('n_jobs', -1),
            random_state=42,
            verbosity=0,
        )
        self.direction_clf = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=3,
            eval_metric='mlogloss',
            **common_params,
        )
        self.barrier_up_reg = xgb.XGBRegressor(
            objective='reg:squarederror',
            **common_params,
        )
        self.barrier_down_reg = xgb.XGBRegressor(
            objective='reg:squarederror',
            **common_params,
        )
        logger.info(f"XGBoost khởi tạo: n_estimators={common_params['n_estimators']}")


# ------------------------------------------------------------------ #
#  CATBOOST MODEL                                                       #
# ------------------------------------------------------------------ #

class CatBoostModel(BaseTreeModel):
    """
    Wrapper cho CatBoost với Multi-Task (Direction + Barrier).

    Cấu hình từ config['catboost']:
        iterations     : số cây (iterations)
        learning_rate  : tốc độ học
        depth          : độ sâu tối đa
        l2_leaf_reg    : L2 regularization
        border_count   : số bins cho feature quantization
        task_type      : "CPU" hoặc "GPU"
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.model_name = "CatBoost"
        self._build_models()

    def _build_models(self):
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError:
            raise ImportError(
                "CatBoost chưa được cài. Chạy: pip install catboost"
            )
        cb_cfg = self.cfg.get('catboost', {})
        common_params = dict(
            iterations=cb_cfg.get('iterations', 500),
            learning_rate=cb_cfg.get('learning_rate', 0.05),
            depth=cb_cfg.get('depth', 6),
            l2_leaf_reg=cb_cfg.get('l2_leaf_reg', 3.0),
            border_count=cb_cfg.get('border_count', 128),
            task_type=cb_cfg.get('task_type', 'CPU'),
            random_seed=42,
            verbose=0,
        )
        self.direction_clf = CatBoostClassifier(
            loss_function='MultiClass',
            classes_count=3,
            class_weights=[1, 3, 3],  # Tăng weight cho Long/Short
            **common_params,
        )
        self.barrier_up_reg = CatBoostRegressor(
            loss_function='RMSE',
            **common_params,
        )
        self.barrier_down_reg = CatBoostRegressor(
            loss_function='RMSE',
            **common_params,
        )
        logger.info(f"CatBoost khởi tạo: iterations={common_params['iterations']}")


# ------------------------------------------------------------------ #
#  SVM MODEL                                                            #
# ------------------------------------------------------------------ #

class SVMModel(BaseTreeModel):
    """
    Wrapper cho SVM (Support Vector Machine) với Multi-Task (Direction + Barrier).

    Cấu hình từ config['svm']:
        C             : tham số phạt
        kernel        : kernel ('rbf', 'linear', 'poly', 'sigmoid')
        gamma         : hệ số gamma ('scale', 'auto' hoặc float)
        epsilon       : epsilon-tube cho SVR
        probability   : có tính xác suất cho classifier không (bắt buộc True)
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.model_name = "SVM"
        self._build_models()

    def _build_models(self):
        try:
            from sklearn.svm import SVC, SVR
        except ImportError:
            raise ImportError(
                "scikit-learn chưa được cài. Chạy: pip install scikit-learn"
            )
        svm_cfg = self.cfg.get('svm', {})
        C = svm_cfg.get('C', 1.0)
        kernel = svm_cfg.get('kernel', 'rbf')
        gamma = svm_cfg.get('gamma', 'scale')
        probability = svm_cfg.get('probability', True)
        epsilon = svm_cfg.get('epsilon', 0.1)

        self.direction_clf = SVC(
            C=C,
            kernel=kernel,
            gamma=gamma,
            probability=probability,
            class_weight='balanced',
            random_state=42
        )
        self.barrier_up_reg = SVR(
            C=C,
            kernel=kernel,
            gamma=gamma,
            epsilon=epsilon
        )
        self.barrier_down_reg = SVR(
            C=C,
            kernel=kernel,
            gamma=gamma,
            epsilon=epsilon
        )
        logger.info(f"SVM khởi tạo: C={C}, kernel={kernel}, probability={probability}")


# ------------------------------------------------------------------ #
#  HELPER: Chuẩn bị dữ liệu dạng 2D cho Tree Models                   #
# ------------------------------------------------------------------ #

def prepare_flat_features(
    df,
    feature_columns: list,
    sequence_length: int,
    target_column: str = 'target',
    barrier_up_col: str = 'barrier_up',
    barrier_down_col: str = 'barrier_down',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Chuyển DataFrame thành dữ liệu flat 2D cho Tree-based models.

    Mỗi sample = cửa sổ trượt [seq_len, num_features] được flatten thành [seq_len * num_features].
    Nhãn lấy từ hàng cuối của mỗi cửa sổ.

    Trả về:
        X_flat : [N, seq_len * num_features]
        y_dir  : [N] int
        y_bar  : [N, 2] float — [barrier_up, barrier_down]
    """
    features = df[feature_columns].values.astype(np.float32)
    labels   = df[target_column].values.astype(np.int64)
    bar_up   = df[barrier_up_col].values.astype(np.float32)
    bar_down = df[barrier_down_col].values.astype(np.float32)

    N = len(features)
    n_samples = N - sequence_length

    if n_samples <= 0:
        logger.warning(
            f"Dữ liệu ({N} hàng) nhỏ hơn sequence_length ({sequence_length}). "
            f"Không thể tạo sample."
        )
        return np.array([]), np.array([]), np.array([])

    X_flat = np.zeros((n_samples, sequence_length * len(feature_columns)), dtype=np.float32)
    y_dir  = np.zeros(n_samples, dtype=np.int64)
    y_bar  = np.zeros((n_samples, 2), dtype=np.float32)

    for i in range(n_samples):
        window = features[i:i + sequence_length]          # [seq_len, num_features]
        X_flat[i] = window.flatten()
        y_dir[i]  = labels[i + sequence_length - 1]
        y_bar[i]  = [bar_up[i + sequence_length - 1], bar_down[i + sequence_length - 1]]

    return X_flat, y_dir, y_bar
