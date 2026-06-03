"""
=============================================================
MODULE: src/infrastructure/dataset.py
MỤC ĐÍCH: Chuyển đổi DataFrame thành PyTorch Dataset (Cửa sổ trượt)
=============================================================

CLASS TradingDataset:
    - Kế thừa torch.utils.data.Dataset
    - Cắt DataFrame thành các cửa sổ trượt (Sliding Window)
    - Mỗi sample: X = 1000 cây nến liên tiếp, y = nhãn cây nến cuối
    - Output: X [seq_len, num_features], y_dir (scalar), y_barrier [2]

    THAY ĐỔI SO VỚI PHIÊN BẢN CŨ:
        __getitem__ nay trả về TUPLE 3 PHẦN TỬ (cho Multi-Task Learning):
            (X, y_direction, y_barrier)
            - y_direction: LongTensor (scalar) — nhãn 0/1/2 cho Direction Head
            - y_barrier  : FloatTensor [2]     — [barrier_up, barrier_down] cho Barrier Head

CLASS MonthlyDataSplitter:
    - Tiện ích tách dữ liệu theo tháng (giữ nguyên)
    - Hỗ trợ cơ chế cuốn chiếu (Walk-forward / Rolling Window)

LIÊN KẾT:
    - Calculator: src/domain/features/calculator.py
                  → cung cấp cột 'target', 'barrier_up', 'barrier_down'
    - Pipeline  : src/application/train_pipeline.py
                  → unpack (batch_x, batch_y_dir, batch_y_barrier) từ DataLoader
    - Loss      : src/domain/models/loss.py → MultiTaskTradingLoss
"""

import logging
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


class TradingDataset(Dataset):
    """
    PyTorch Dataset cho bài toán Multi-Task dự đoán đảo chiều BTC.

    Cơ chế Cửa sổ trượt (Sliding Window):
        Với DataFrame có N hàng và sequence_length = L:
        - Tổng số sample = N - L
        - Sample thứ i:
            X[i]         = features[i : i+L]               → [L, num_features]
            y_dir[i]     = target[i+L-1]                   → scalar (0/1/2)
            y_barrier[i] = [barrier_up[i+L-1],
                            barrier_down[i+L-1]]            → [2] float

    Định dạng output của __getitem__:
        X        : torch.FloatTensor   [seq_len, num_features]
        y_dir    : torch.LongTensor    []          (nhãn direction: 0=Hold,1=Long,2=Short)
        y_barrier: torch.FloatTensor   [2]         ([alpha_up, alpha_down])

    Tham số:
        df              (pd.DataFrame): DataFrame đã qua FeatureCalculator
        feature_columns (list[str])   : Danh sách tên cột đặc trưng
        sequence_length (int)         : Độ dài cửa sổ trượt (mặc định 1000)
        target_column   (str)         : Tên cột nhãn direction (mặc định 'target')
        barrier_up_col  (str)         : Tên cột barrier_up (mặc định 'barrier_up')
        barrier_down_col(str)         : Tên cột barrier_down (mặc định 'barrier_down')
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        sequence_length: int = 1000,
        target_column: str = 'target',
        barrier_up_col: str = 'barrier_up',
        barrier_down_col: str = 'barrier_down',
    ):
        self.sequence_length = sequence_length
        self.feature_columns = feature_columns
        self.target_column   = target_column

        # ----------------------------------------------------------------
        # Kiểm tra sự tồn tại của cột barrier; nếu không có → tạo giá trị mặc định
        # (Đảm bảo tương thích ngược với code chạy trước khi có MTL)
        # ----------------------------------------------------------------
        self._has_barrier = (barrier_up_col in df.columns and
                             barrier_down_col in df.columns)
        if not self._has_barrier:
            logger.warning(
                f"Không tìm thấy cột '{barrier_up_col}' hoặc '{barrier_down_col}'. "
                f"Barrier targets sẽ là zeros. "
                f"Hãy chạy FeatureCalculator.compute() để tạo đủ cột."
            )

        # Trích xuất ma trận đặc trưng và mảng nhãn dưới dạng numpy
        # để tăng tốc độ truy xuất trong __getitem__
        self.features = df[feature_columns].values.astype(np.float32)  # [N, F]
        self.labels   = df[target_column].values.astype(np.int64)       # [N]

        if self._has_barrier:
            self.barrier_up   = df[barrier_up_col].values.astype(np.float32)   # [N]
            self.barrier_down = df[barrier_down_col].values.astype(np.float32) # [N]
        else:
            self.barrier_up   = np.zeros(len(df), dtype=np.float32)
            self.barrier_down = np.zeros(len(df), dtype=np.float32)

        self.n_samples = len(self.features)
        self.n_windows = max(0, self.n_samples - sequence_length)

        if self.n_windows == 0:
            logger.warning(
                f"TradingDataset: Không có sample nào! "
                f"n_samples={self.n_samples} < sequence_length={sequence_length}. "
                f"Cần ít nhất {sequence_length + 1} hàng dữ liệu."
            )
        else:
            logger.info(
                f"TradingDataset: {self.n_windows} windows từ {self.n_samples} nến "
                f"(seq_len={sequence_length}, features={len(feature_columns)}, "
                f"barrier={'OK' if self._has_barrier else 'zeros'})"
            )

    def __len__(self) -> int:
        """Tổng số cửa sổ trượt có thể lấy từ dataset."""
        return self.n_windows

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Lấy sample thứ idx — Trả về TUPLE 3 PHẦN TỬ cho Multi-Task Learning.

        Cơ chế cắt cửa sổ:
            - Bắt đầu từ hàng idx (inclusive)
            - Kết thúc tại hàng idx + sequence_length (exclusive)
            - Nhãn = nhãn của hàng CUỐI CÙNG trong cửa sổ = idx + sequence_length - 1

        Trả về:
            x        : FloatTensor [seq_len, num_features] — ma trận đặc trưng
            y_dir    : LongTensor  []                      — nhãn direction (0/1/2)
            y_barrier: FloatTensor [2]                     — [alpha_up, alpha_down]
        """
        start_idx = idx
        end_idx   = idx + self.sequence_length
        label_idx = end_idx - 1   # Nhãn của nến CUỐI CÙNG trong cửa sổ

        # Ma trận đặc trưng: [seq_len, num_features]
        x = torch.from_numpy(self.features[start_idx:end_idx].copy())

        # Direction label: scalar LongTensor (0=Hold, 1=Long, 2=Short)
        y_dir = torch.tensor(self.labels[label_idx], dtype=torch.long)

        # Barrier targets: FloatTensor [2] — [alpha_up, alpha_down]
        y_barrier = torch.tensor(
            [self.barrier_up[label_idx], self.barrier_down[label_idx]],
            dtype=torch.float32
        )

        return x, y_dir, y_barrier

    def get_class_weights(self) -> torch.Tensor:
        """
        Tính trọng số lớp để xử lý mất cân bằng nhãn (Imbalanced Data).

        Công thức:
            class_weight[c] = N_total / (N_classes * count[c])
            → Lớp hiếm (Long/Short) có trọng số CAO hơn
            → Lớp phổ biến (Hold) có trọng số THẤP hơn

        Áp dụng vào: TradingObjectiveLoss(alpha=class_weights)

        Trả về:
            Tensor [num_classes] — trọng số cho từng lớp (0, 1, 2)
        """
        # Chỉ lấy nhãn của cây nến cuối cùng trong mỗi cửa sổ
        # (tương ứng với nhãn mà model sẽ học)
        end_labels = self.labels[self.sequence_length - 1:]  # [n_windows]

        unique_classes, counts = np.unique(end_labels, return_counts=True)
        n_total   = len(end_labels)
        n_classes = 3   # 0=Hold, 1=Long, 2=Short

        weights = np.ones(n_classes, dtype=np.float32)
        for cls, cnt in zip(unique_classes, counts):
            weights[cls] = n_total / (n_classes * cnt)

        weight_tensor = torch.tensor(weights, dtype=torch.float32)
        logger.info(
            f"  Class weights: "
            f"Hold(0)={weights[0]:.3f}, Long(1)={weights[1]:.3f}, "
            f"Short(2)={weights[2]:.3f}"
        )
        return weight_tensor


class MonthlyDataSplitter:
    """
    Tiện ích tách dữ liệu theo tháng để hỗ trợ cơ chế cuốn chiếu Walk-forward.

    Hỗ trợ 3 chiến lược:
        1. Expanding Window: train = [start, month_N-1], test = [month_N]
        2. Fine-tune:        train_ft = [month_N - ft_months, month_N-1]
        3. Ensemble:         kết hợp cả 2 trên

    Tham số:
        df             (pd.DataFrame): DataFrame đã có cột 'time' (datetime)
        time_column    (str)         : Tên cột thời gian
        sequence_length(int)         : Độ dài cửa sổ (để đảm bảo train đủ dữ liệu)
    """

    def __init__(self, df: pd.DataFrame, time_column: str = 'time',
                 sequence_length: int = 1000):
        self.df              = df.copy()
        self.time_column     = time_column
        self.sequence_length = sequence_length

        self.df['_period'] = self.df[time_column].dt.to_period('M')
        self.all_periods   = sorted(self.df['_period'].unique())
        logger.info(
            f"MonthlyDataSplitter: {len(self.all_periods)} tháng dữ liệu "
            f"từ {self.all_periods[0]} đến {self.all_periods[-1]}"
        )

    def get_all_periods(self) -> list:
        """Trả về danh sách tất cả các Period (tháng) trong dữ liệu."""
        return self.all_periods

    def get_expanding_split(
        self, predict_period, base_train_months: int = 6
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Lấy dữ liệu theo chiến lược Expanding Window.

        Trả về:
            (df_train, df_test): df_train = tất cả TRƯỚC predict_period;
                                 df_test  = đúng tháng predict_period
        """
        period_idx = self.all_periods.index(predict_period)
        if period_idx < base_train_months:
            raise ValueError(
                f"Không đủ dữ liệu: predict_period={predict_period} "
                f"ở vị trí {period_idx}, cần ít nhất {base_train_months} tháng trước."
            )

        train_periods = self.all_periods[:period_idx]
        df_train = self.df[self.df['_period'].isin(train_periods)].copy()
        df_test  = self.df[self.df['_period'] == predict_period].copy()

        logger.info(
            f"    Expanding split [{predict_period}]: "
            f"train={len(df_train)} nến ({len(train_periods)} tháng), "
            f"test={len(df_test)} nến"
        )
        return df_train, df_test

    def get_finetune_split(
        self, predict_period, base_train_months: int = 6,
        fine_tune_months: int = 3
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Lấy dữ liệu theo chiến lược Fine-tune.

        Trả về:
            (df_base_train, df_finetune_train, df_test)
        """
        period_idx = self.all_periods.index(predict_period)
        if period_idx < base_train_months:
            raise ValueError(
                f"Không đủ dữ liệu: cần ít nhất {base_train_months} tháng trước "
                f"predict_period={predict_period}."
            )

        base_periods = self.all_periods[:base_train_months]
        ft_end_idx   = period_idx
        ft_start_idx = max(0, ft_end_idx - fine_tune_months)
        ft_periods   = self.all_periods[ft_start_idx:ft_end_idx]

        df_base     = self.df[self.df['_period'].isin(base_periods)].copy()
        df_finetune = self.df[self.df['_period'].isin(ft_periods)].copy()
        df_test     = self.df[self.df['_period'] == predict_period].copy()

        logger.info(
            f"    Fine-tune split [{predict_period}]: "
            f"base={len(df_base)} nến, "
            f"finetune={len(df_finetune)} nến ({len(ft_periods)} tháng), "
            f"test={len(df_test)} nến"
        )
        return df_base, df_finetune, df_test

    def get_predict_periods(self, base_train_months: int = 6) -> list:
        """
        Lấy danh sách các tháng có thể dự đoán (đủ dữ liệu train trước đó).
        """
        return self.all_periods[base_train_months:]


def create_dataloader(
    df: pd.DataFrame,
    feature_columns: List[str],
    sequence_length: int = 1000,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    target_column: str = 'target',
) -> Tuple[Optional[DataLoader], Optional[torch.Tensor]]:
    """
    Factory function tạo DataLoader từ DataFrame cho Multi-Task Learning.

    Batch trả về từ DataLoader sẽ là tuple 3 phần tử:
        (batch_x, batch_y_dir, batch_y_barrier)
        - batch_x        : FloatTensor [B, seq_len, num_features]
        - batch_y_dir    : LongTensor  [B]       — nhãn direction
        - batch_y_barrier: FloatTensor [B, 2]    — [alpha_up, alpha_down]

    Tham số:
        df             : DataFrame đã qua FeatureCalculator
        feature_columns: Danh sách cột đặc trưng (loại trừ target, barrier, time)
        sequence_length: Độ dài cửa sổ trượt
        batch_size     : Kích thước batch
        shuffle        : Xáo trộn dữ liệu khi train, False khi val/test
        num_workers    : Số workers song song cho DataLoader
        target_column  : Tên cột nhãn direction

    Trả về:
        (DataLoader, class_weights) hoặc (None, None) nếu dataset rỗng
    """
    dataset = TradingDataset(
        df=df,
        feature_columns=feature_columns,
        sequence_length=sequence_length,
        target_column=target_column,
    )

    if len(dataset) == 0:
        logger.warning("Dataset rỗng! Không thể tạo DataLoader.")
        return None, None

    class_weights = dataset.get_class_weights()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True if shuffle else False,
    )

    return loader, class_weights
