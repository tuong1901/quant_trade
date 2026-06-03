"""
=============================================================
MODULE: src/domain/features/calculator.py
MỤC ĐÍCH: Tính toán chỉ báo kỹ thuật & Gắn nhãn đỉnh/đáy
=============================================================

CLASS FeatureCalculator:
    - Nhận DataFrame OHLCV thô
    - Tính toán các chỉ báo kỹ thuật (RSI, MACD, Bollinger Bands, ATR, v.v.)
    - Gắn nhãn (Direction Label): 0 = Hold, 1 = Long (Sắp tăng/Đáy), 2 = Short (Đỉnh)
    - Tính toán Barrier Targets (alpha_up, alpha_down) theo ATR cho Barrier Head
    - Trả về DataFrame sạch với đầy đủ features + cột target + cột barrier

COTÙM (tóm lược các cột mới):
    target      (int):   0=Hold, 1=Long, 2=Short  → Yêu cầu Direction Head
    barrier_up  (float): alpha_up  = độ rộng TP so với giá hiện tại → Yêu cầu Barrier Head
    barrier_down(float): alpha_down = độ rộng SL so với giá hiện tại → Yêu cầu Barrier Head
"""

import logging
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

logger = logging.getLogger(__name__)


class FeatureCalculator:
    """
    Bộ tính toán đặc trưng kỹ thuật, gắn nhãn hướng (Direction) và tính Barrier Targets.

    Tham số:
        labeling_order (int): Số cây nến nhìn trước/sau để xác định đỉnh/đáy.
                              Đáy cục bộ: close[i] là min trong [i-order, i+order] → Label 1 (Long)
                              Đỉnh cục bộ: close[i] là max trong [i-order, i+order] → Label 2 (Short)
        tp_atr_multiplier  (float): Bội số ATR để tính chiều rộng Take Profit
        sl_atr_multiplier  (float): Bội số ATR để tính chiều rộng Stop Loss
        min_barrier_pct    (float): % tối thiểu của rào cản (tránh noise)
        max_barrier_pct    (float): % tối đa của rào cản (giới hạn thực tế)
    """

    def __init__(
        self,
        labeling_order: int = 5,
        tp_atr_multiplier: float = 2.0,
        sl_atr_multiplier: float = 1.0,
        min_barrier_pct: float = 0.003,
        max_barrier_pct: float = 0.10,
    ):
        self.labeling_order = labeling_order
        self.tp_atr_multiplier = tp_atr_multiplier
        self.sl_atr_multiplier = sl_atr_multiplier
        self.min_barrier_pct = min_barrier_pct
        self.max_barrier_pct = max_barrier_pct
        logger.info(
            f"FeatureCalculator khởi tạo: labeling_order={labeling_order}, "
            f"TP_ATR={tp_atr_multiplier}x, SL_ATR={sl_atr_multiplier}x"
        )

    # ------------------------------------------------------------------ #
    #  PHƯƠNG THỨC CÔNG KHAI CHÍNH                                         #
    # ------------------------------------------------------------------ #

    def compute(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """
        Quy trình chính: làm sạch dữ liệu → tính chỉ báo → gắn nhãn → tính barrier targets.

        Tham số:
            df_raw: DataFrame chứa cột ['time', 'open', 'high', 'low', 'close']
                    (có thể có hoặc không có cột 'volume')

        Trả về:
            DataFrame sạch với các cột đặc trưng + cột 'target' (0/1/2) +
            cột 'barrier_up' và 'barrier_down' (float, regression targets).
            Các hàng NaN đã được loại bỏ hoàn toàn.
        """
        logger.info("Bắt đầu quy trình tính toán đặc trưng và gắn nhãn...")

        # Bước 1: Làm sạch và chuẩn hóa tên cột
        df = self._clean_dataframe(df_raw)

        # Bước 2: Tính toán chỉ báo kỹ thuật
        logger.info("  [1/4] Đang tính toán chỉ báo kỹ thuật...")
        df = self._compute_technical_indicators(df)

        # Bước 3: Gắn nhãn đỉnh/đáy cục bộ (Direction Label)
        logger.info("  [2/4] Đang gắn nhãn đỉnh/đáy cục bộ...")
        df = self._label_local_extrema(df)

        # Bước 4: Tính Barrier Targets (alpha_up, alpha_down) dựa trên ATR
        logger.info("  [3/4] Đang tính Barrier Targets (alpha_up, alpha_down)...")
        df = self._compute_barrier_targets(df)

        # Bước 5: Loại bỏ hàng NaN phát sinh do tính chỉ báo
        before_count = len(df)
        df = df.dropna().reset_index(drop=True)
        after_count = len(df)
        logger.info(f"  [4/4] Làm sạch NaN: {before_count} → {after_count} hàng "
                    f"(loại bỏ {before_count - after_count} hàng đầu)")

        # Thống kê phân phối nhãn
        label_counts = df['target'].value_counts().sort_index()
        logger.info(f"  Phân phối nhãn: "
                    f"0(Hold)={label_counts.get(0, 0)}, "
                    f"1(Long/Đáy)={label_counts.get(1, 0)}, "
                    f"2(Short/Đỉnh)={label_counts.get(2, 0)}")
        logger.info(
            f"  Barrier targets: "
            f"alpha_up  mean={df['barrier_up'].mean():.4f} | std={df['barrier_up'].std():.4f}\n"
            f"                  alpha_down mean={df['barrier_down'].mean():.4f} | std={df['barrier_down'].std():.4f}"
        )
        logger.info(f"Hoàn tất! Tổng số features: {len(self.get_feature_columns(df))}")

        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list:
        """
        Trả về danh sách tên cột đặc trưng (loại trừ các cột nhãn và barrier targets).
        """
        exclude_cols = {'time', 'target', 'barrier_up', 'barrier_down'}
        return [c for c in df.columns if c not in exclude_cols]

    # ------------------------------------------------------------------ #
    #  BƯỚC 1: LÀM SẠCH DATAFRAME                                         #
    # ------------------------------------------------------------------ #

    def _clean_dataframe(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Chuẩn hóa tên cột, parse datetime, sắp xếp theo thời gian."""
        df = df_raw.copy()
        # Chuẩn hóa tên cột về chữ thường
        df.columns = [c.strip().lower() for c in df.columns]

        # Kiểm tra các cột bắt buộc
        required = {'open', 'high', 'low', 'close'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame thiếu cột bắt buộc: {missing}")

        # Parse cột thời gian nếu có
        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'], utc=True)
            df = df.sort_values('time').reset_index(drop=True)

        # Ép kiểu số thực
        for col in ['open', 'high', 'low', 'close']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Xử lý cột volume nếu không tồn tại
        if 'volume' not in df.columns:
            logger.warning("Không có cột 'volume'. Tạo cột volume giả = 1.")
            df['volume'] = 1.0
        else:
            df['volume'] = pd.to_numeric(df['volume'], errors='coerce').fillna(1.0)

        return df

    # ------------------------------------------------------------------ #
    #  BƯỚC 2: TÍNH TOÁN CHỈ BÁO KỸ THUẬT                                 #
    # ------------------------------------------------------------------ #

    def _compute_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tính toán các chỉ báo kỹ thuật theo yêu cầu:
            - Đặc trưng giá cơ bản: log_return, price_range, body_ratio, close_position
            - ATR: atr_14, atr_14_norm, atr_50, atr_50_norm
            - Supertrend (50, 6): supertrend, supertrend_dir, dist_supertrend
            - MACD (12, 26, 9) chuẩn TradingView: macd_line, macd_signal, macd_histogram, macd_line_norm, macd_histogram_norm
            - Bollinger Bands (20, 2): bb_upper, bb_lower, bb_basis, dist_bb_upper, dist_bb_lower, dist_bb_basis
            - Moving Averages (200, 34, 89): ma_200, ema_34, ema_89, dist_ma_200, dist_ema_34, dist_ema_89
            - Volume features: vol_ratio
        """
        close = df['close']
        high = df['high']
        low = df['low']
        open_ = df['open']
        volume = df['volume']

        # --- Đặc trưng giá cơ bản ---
        df['log_return'] = np.log(close / close.shift(1))
        df['price_range'] = (high - low) / close
        df['body_size'] = (close - open_).abs() / close
        df['upper_wick'] = (high - np.maximum(open_, close)) / close
        df['lower_wick'] = (np.minimum(open_, close) - low) / close
        df['body_ratio'] = (close - open_).abs() / (high - low + 1e-8)
        df['close_position'] = (close - low) / (high - low + 1e-8)

        # --- ATR (Average True Range) ---
        df['atr_14'] = self._compute_atr(high, low, close, period=14)
        df['atr_14_norm'] = df['atr_14'] / close
        df['atr_50'] = self._compute_atr(high, low, close, period=50)
        df['atr_50_norm'] = df['atr_50'] / close

        # --- Supertrend (50, 6) ---
        supertrend, direction = self._compute_supertrend(df, period=50, multiplier=6.0)
        df['supertrend'] = supertrend
        df['supertrend_dir'] = direction
        df['dist_supertrend'] = (close - supertrend) / close

        # --- MACD (12, 26, 9) ---
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        df['macd_line'] = ema_12 - ema_26
        df['macd_signal'] = df['macd_line'].ewm(span=9, adjust=False).mean()
        df['macd_histogram'] = df['macd_line'] - df['macd_signal']
        df['macd_line_norm'] = df['macd_line'] / close
        df['macd_histogram_norm'] = df['macd_histogram'] / close

        # --- Bollinger Bands (20, 2) ---
        bb_basis = close.rolling(window=20).mean()
        bb_std = close.rolling(window=20).std()
        df['bb_upper'] = bb_basis + 2 * bb_std
        df['bb_lower'] = bb_basis - 2 * bb_std
        df['bb_basis'] = bb_basis
        # Đo khoảng cách đến các bands
        df['dist_bb_upper'] = (close - df['bb_upper']) / close
        df['dist_bb_lower'] = (close - df['bb_lower']) / close
        df['dist_bb_basis'] = (close - df['bb_basis']) / close

        # --- Moving Averages (200, 34, 89) ---
        df['ma_200'] = close.rolling(window=200).mean()
        df['ema_34'] = close.ewm(span=34, adjust=False).mean()
        df['ema_89'] = close.ewm(span=89, adjust=False).mean()
        # Đo khoảng cách đến các MA
        df['dist_ma_200'] = (close - df['ma_200']) / close
        df['dist_ema_34'] = (close - df['ema_34']) / close
        df['dist_ema_89'] = (close - df['ema_89']) / close

        # --- Volume ---
        vol_ma_20 = volume.rolling(window=20).mean()
        df['vol_ratio'] = volume / (vol_ma_20 + 1e-8)

        return df

    def _compute_supertrend(self, df: pd.DataFrame, period: int = 50, multiplier: float = 6.0):
        """
        Tính toán Supertrend indicator.
        """
        high = df['high']
        low = df['low']
        close = df['close']
        
        # Calculate ATR
        atr = self._compute_atr(high, low, close, period)
        
        # Calculate basic upper and lower bands
        hl2 = (high + low) / 2
        basic_upperband = hl2 + (multiplier * atr)
        basic_lowerband = hl2 - (multiplier * atr)
        
        # Initialize final bands and supertrend arrays
        final_upperband = np.zeros(len(df))
        final_lowerband = np.zeros(len(df))
        supertrend = np.zeros(len(df))
        direction = np.ones(len(df)) # 1 for uptrend, -1 for downtrend
        
        for i in range(1, len(df)):
            # Final Upper Band
            if basic_upperband[i] < final_upperband[i-1] or close[i-1] > final_upperband[i-1]:
                final_upperband[i] = basic_upperband[i]
            else:
                final_upperband[i] = final_upperband[i-1]
                
            # Final Lower Band
            if basic_lowerband[i] > final_lowerband[i-1] or close[i-1] < final_lowerband[i-1]:
                final_lowerband[i] = basic_lowerband[i]
            else:
                final_lowerband[i] = final_lowerband[i-1]
                
            # Supertrend and Direction
            if supertrend[i-1] == final_upperband[i-1] and close[i] <= final_upperband[i]:
                supertrend[i] = final_upperband[i]
                direction[i] = -1
            elif supertrend[i-1] == final_upperband[i-1] and close[i] > final_upperband[i]:
                supertrend[i] = final_lowerband[i]
                direction[i] = 1
            elif supertrend[i-1] == final_lowerband[i-1] and close[i] >= final_lowerband[i]:
                supertrend[i] = final_lowerband[i]
                direction[i] = 1
            elif supertrend[i-1] == final_lowerband[i-1] and close[i] < final_lowerband[i]:
                supertrend[i] = final_upperband[i]
                direction[i] = -1

        # Handle NaNs or first values by propagating
        return pd.Series(supertrend, index=df.index), pd.Series(direction, index=df.index)

    def _compute_atr(self, high: pd.Series, low: pd.Series,
                     close: pd.Series, period: int = 14) -> pd.Series:
        """
        Tính ATR (Average True Range).

        True Range = max(high - low, |high - prev_close|, |low - prev_close|)
        ATR = EWM(True Range, alpha=1/period)  # Wilder's smoothing
        """
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.ewm(alpha=1.0 / period, adjust=False).mean()
        return atr

    # ------------------------------------------------------------------ #
    #  BƯỚC 3: GẮN NHÃN ĐỈNH/ĐÁY CỤC BỘ                                  #
    # ------------------------------------------------------------------ #

    def _label_local_extrema(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Thuật toán gắn nhãn đỉnh/đáy cục bộ dựa trên giá đóng cửa.

        Thuật toán:
            - Sử dụng scipy.signal.argrelextrema để tìm các chỉ số cực trị cục bộ.
            - argrelextrema(close, np.less, order=k): tìm đáy cục bộ
              → close[i] < close[i-k..i-1] VÀ close[i] < close[i+1..i+k]
            - argrelextrema(close, np.greater, order=k): tìm đỉnh cục bộ
              → close[i] > close[i-k..i-1] VÀ close[i] > close[i+1..i+k]
            - k = labeling_order (số cây nến nhìn trước/sau)

        Nhãn (Direction):
            0 = Hold  — nến thường / không có xu hướng rõ ràng
            1 = Long  — đáy cục bộ (local minimum → tín hiệu Long)
            2 = Short — đỉnh cục bộ (local maximum → tín hiệu Short)
        """
        close_values = df['close'].values

        # Khởi tạo toàn bộ nhãn là 0 (Hold)
        labels = np.zeros(len(df), dtype=int)

        # Tìm chỉ số của các đáy cục bộ (giá đóng cửa là điểm nhỏ nhất cục bộ)
        local_min_indices = argrelextrema(
            close_values, np.less, order=self.labeling_order
        )[0]

        # Tìm chỉ số của các đỉnh cục bộ (giá đóng cửa là điểm lớn nhất cục bộ)
        local_max_indices = argrelextrema(
            close_values, np.greater, order=self.labeling_order
        )[0]

        # Gán nhãn 1 (Long) cho các đáy cục bộ
        labels[local_min_indices] = 1

        # Gán nhãn 2 (Short) cho các đỉnh cục bộ
        # Trường hợp trùng (rất hiếm): đỉnh ưu tiên hơn đáy
        labels[local_max_indices] = 2

        df['target'] = labels

        logger.info(f"    Tìm thấy {len(local_min_indices)} đáy cục bộ (Long/nhãn 1) "
                    f"và {len(local_max_indices)} đỉnh cục bộ (Short/nhãn 2) "
                    f"với order={self.labeling_order}")

        return df

    # ------------------------------------------------------------------ #
    #  BƯỚC 4: TÍNH BARRIER TARGETS (ALPHA_UP, ALPHA_DOWN)                #
    # ------------------------------------------------------------------ #

    def _compute_barrier_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tính toán các giá trị độ rộng rào cản (Barrier Targets) dựa trên ATR.

        Mục đích:
            Cung cấp regression targets (alpha_up, alpha_down) cho Barrier Head.
            Model sẽ học dự đoán các giá trị này để đặt TP/SL động.

        Công thức:
            ATR_norm[i] = ATR[i] / close[i]   → tỷ lệ biến động chuẩn hóa

            barrier_up[i]   = clip(
                tp_atr_multiplier * ATR_norm[i],
                min_barrier_pct, max_barrier_pct
            )
            barrier_down[i] = clip(
                sl_atr_multiplier * ATR_norm[i],
                min_barrier_pct, max_barrier_pct
            )

        Ý nghĩa:
            barrier_up[i]   ≈ 0.02 → TP đặt cách giá hiện tại 2% (Long: giá * 1.02)
            barrier_down[i] ≈ 0.01 → SL đặt cách giá hiện tại 1% (Long: giá * 0.99)

        Cột thêm vào DataFrame:
            barrier_up   (float): alpha_up  ∈ [min_barrier_pct, max_barrier_pct]
            barrier_down (float): alpha_down ∈ [min_barrier_pct, max_barrier_pct]
        """
        # Sử dụng ATR đã tính trong _compute_technical_indicators
        if 'atr_14' not in df.columns or 'close' not in df.columns:
            raise ValueError(
                "Thiếu cột 'atr_14' hoặc 'close'. "
                "Hãy gọi _compute_technical_indicators() trước."
            )

        close = df['close'].values
        atr = df['atr_14'].values

        # Chuẩn hóa ATR theo giá: đưa về tỷ lệ phần trăm
        # Tránh chia cho 0 bằng epsilon
        atr_norm = atr / (close + 1e-8)

        # Tính chiều rộng rào cản TP (alpha_up) theo bội số ATR
        barrier_up = self.tp_atr_multiplier * atr_norm

        # Tính chiều rộng rào cản SL (alpha_down) theo bội số ATR
        barrier_down = self.sl_atr_multiplier * atr_norm

        # Giới hạn giá trị trong khoảng hợp lý để tránh nhiễu và giá trị ngoại lệ
        barrier_up = np.clip(barrier_up, self.min_barrier_pct, self.max_barrier_pct)
        barrier_down = np.clip(barrier_down, self.min_barrier_pct, self.max_barrier_pct)

        df['barrier_up'] = barrier_up.astype(np.float32)
        df['barrier_down'] = barrier_down.astype(np.float32)

        logger.info(
            f"    Barrier Targets đã tính: "
            f"alpha_up=[{barrier_up.min():.4f}, {barrier_up.max():.4f}], "
            f"alpha_down=[{barrier_down.min():.4f}, {barrier_down.max():.4f}]"
        )

        return df
