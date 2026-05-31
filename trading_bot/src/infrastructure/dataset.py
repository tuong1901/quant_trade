"""
=============================================================
MODULE: src/infrastructure/dataset.py
MỤC ĐÍCH: Chuyển đổi DataFrame thành PyTorch Dataset (Cửa sổ trượt)
=============================================================

CLASS TradingDataset:
    - Kế thừa torch.utils.data.Dataset
    - Cắt DataFrame thành các cửa sổ trượt (Sliding Window)
    - Mỗi sample: X = 1000 cây nến liên tiếp, y = nhãn cây nến cuối
    - Output: X [1000, num_features], y (scalar)

CLASS MonthlyDataSplitter:
    - Tiện ích tách dữ liệu theo tháng
    - Hỗ trợ cơ chế cuốn chiếu (Walk-forward / Rolling Window)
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
    PyTorch Dataset cho bài toán dự đoán đảo chiều BTC.

    Cơ chế Cửa sổ trượt (Sliding Window):
        Với DataFrame có N hàng và sequence_length = L:
        - Tổng số sample = N - L
        - Sample thứ i: X[i] = df[i : i+L], y[i] = df['target'][i+L-1]
          (nhãn của cây nến CUỐI CÙNG trong cửa sổ L nến)

    Định dạng output:
        X: torch.FloatTensor   [sequence_length, num_features]
        y: torch.LongTensor    [] (scalar nhãn 0/1/2)

    Tham số:
        df             (pd.DataFrame): DataFrame đã qua FeatureCalculator
        feature_columns(list[str])   : Danh sách tên cột đặc trưng
        sequence_length(int)         : Độ dài cửa sổ trượt (mặc định 1000)
        target_column  (str)         : Tên cột nhãn (mặc định 'target')
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        sequence_length: int = 1000,
        target_column: str = 'target'
    ):
        self.sequence_length = sequence_length
        self.feature_columns = feature_columns
        self.target_column = target_column

        # Trích xuất ma trận đặc trưng và mảng nhãn dưới dạng numpy
        # để tăng tốc độ truy xuất trong __getitem__
        self.features = df[feature_columns].values.astype(np.float32)  # [N, F]
        self.labels = df[target_column].values.astype(np.int64)         # [N]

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
                f"(seq_len={sequence_length}, features={len(feature_columns)})"
            )

    def __len__(self) -> int:
        """Tổng số cửa sổ trượt có thể lấy từ dataset."""
        return self.n_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Lấy sample thứ idx.

        Cơ chế cắt cửa sổ:
            - Bắt đầu từ hàng idx (inclusive)
            - Kết thúc tại hàng idx + sequence_length (exclusive)
            - Nhãn = nhãn của hàng CUỐI CÙNG trong cửa sổ = idx + sequence_length - 1

        Trả về:
            x: FloatTensor [sequence_length, num_features]  - ma trận đặc trưng
            y: LongTensor  []                               - nhãn scalar
        """
        # Cắt cửa sổ trượt: [idx, idx + sequence_length)
        start_idx = idx
        end_idx = idx + self.sequence_length

        # Ma trận đặc trưng: shape [1000, num_features]
        x = torch.from_numpy(self.features[start_idx:end_idx].copy())

        # Nhãn: cây nến cuối cùng của cửa sổ (end_idx - 1 = idx + L - 1)
        y = torch.tensor(self.labels[end_idx - 1], dtype=torch.long)

        return x, y

    def get_class_weights(self) -> torch.Tensor:
        """
        Tính trọng số lớp để xử lý mất cân bằng nhãn (Imbalanced Data).

        Công thức:
            class_weight[c] = N_total / (N_classes * count[c])
            → Lớp hiếm (đỉnh/đáy) có trọng số CAO hơn
            → Lớp phổ biến (nến thường) có trọng số THẤP hơn

        Áp dụng vào: CrossEntropyLoss(weight=class_weights)

        Trả về:
            Tensor [num_classes] - trọng số cho từng lớp
        """
        # Chỉ lấy nhãn của cây nến cuối cùng trong mỗi cửa sổ
        # (tương ứng với nhãn mà model sẽ học)
        end_labels = self.labels[self.sequence_length - 1:]  # [n_windows]

        unique_classes, counts = np.unique(end_labels, return_counts=True)
        n_total = len(end_labels)
        n_classes = 3  # 0, 1, 2

        weights = np.ones(n_classes, dtype=np.float32)
        for cls, cnt in zip(unique_classes, counts):
            # Trọng số tỷ lệ nghịch với tần suất xuất hiện
            weights[cls] = n_total / (n_classes * cnt)

        weight_tensor = torch.tensor(weights, dtype=torch.float32)
        logger.info(f"  Class weights: {dict(zip(unique_classes, weights.round(3)))}")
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
        self.df = df.copy()
        self.time_column = time_column
        self.sequence_length = sequence_length

        # Trích xuất thông tin period (năm-tháng) cho từng hàng
        self.df['_period'] = (
            self.df[time_column].dt.to_period('M')
        )
        # Lấy danh sách các tháng theo thứ tự
        self.all_periods = sorted(self.df['_period'].unique())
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

        Tham số:
            predict_period: Period (tháng) cần dự đoán
            base_train_months: Số tháng tối thiểu cho train set

        Trả về:
            (df_train, df_test): Tuple 2 DataFrame
            - df_train: Tất cả dữ liệu TRƯỚC predict_period
            - df_test:  Dữ liệu CỦA predict_period
        """
        # Tìm vị trí của predict_period trong danh sách
        period_idx = self.all_periods.index(predict_period)

        if period_idx < base_train_months:
            raise ValueError(
                f"Không đủ dữ liệu huấn luyện: predict_period={predict_period} "
                f"ở vị trí {period_idx}, cần ít nhất {base_train_months} tháng trước."
            )

        # Train: từ đầu đến hết tháng trước predict_period
        train_periods = self.all_periods[:period_idx]
        # Test: đúng tháng predict_period
        test_period = predict_period

        df_train = self.df[self.df['_period'].isin(train_periods)].copy()
        df_test = self.df[self.df['_period'] == test_period].copy()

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
            (df_base_train, df_finetune_train, df_test): Tuple 3 DataFrame
            - df_base_train  : Dữ liệu base_train_months đầu tiên (train base model)
            - df_finetune_train: fine_tune_months gần nhất TRƯỚC predict_period
            - df_test        : Dữ liệu CỦA predict_period
        """
        period_idx = self.all_periods.index(predict_period)

        if period_idx < base_train_months:
            raise ValueError(
                f"Không đủ dữ liệu: cần ít nhất {base_train_months} tháng trước "
                f"predict_period={predict_period}."
            )

        # Base train: base_train_months đầu tiên
        base_periods = self.all_periods[:base_train_months]

        # Fine-tune: fine_tune_months gần nhất TRƯỚC predict_period
        # (Không bao gồm predict_period để tránh data leakage)
        ft_end_idx = period_idx
        ft_start_idx = max(0, ft_end_idx - fine_tune_months)
        ft_periods = self.all_periods[ft_start_idx:ft_end_idx]

        # Test: predict_period
        test_period = predict_period

        df_base = self.df[self.df['_period'].isin(base_periods)].copy()
        df_finetune = self.df[self.df['_period'].isin(ft_periods)].copy()
        df_test = self.df[self.df['_period'] == test_period].copy()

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

        Tham số:
            base_train_months: Số tháng tối thiểu cần có để train

        Trả về:
            list[Period]: Các tháng từ index base_train_months đến cuối
        """
        return self.all_periods[base_train_months:]


def create_dataloader(
    df: pd.DataFrame,
    feature_columns: List[str],
    sequence_length: int = 1000,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    target_column: str = 'target'
) -> Tuple[DataLoader, torch.Tensor]:
    """
    Factory function tạo DataLoader từ DataFrame.

    Trả về:
        (DataLoader, class_weights): Tuple của DataLoader và trọng số lớp
    """
    dataset = TradingDataset(
        df=df,
        feature_columns=feature_columns,
        sequence_length=sequence_length,
        target_column=target_column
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
        drop_last=False
    )

    return loader, class_weights
