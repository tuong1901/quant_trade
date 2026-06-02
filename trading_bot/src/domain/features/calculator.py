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
        Tính toán đầy đủ bộ chỉ báo kỹ thuật để mở rộng vector đặc trưng.

        Danh sách chỉ báo:
            - Giá cơ bản: log_return, price_range, body_ratio
            - RSI (14 kỳ): chỉ báo động lượng
            - MACD (12/26/9): xu hướng và động lượng
            - Bollinger Bands (20 kỳ): biến động
            - ATR (14 kỳ): biến động thực tế trung bình
            - Moving Averages: SMA20, SMA50, EMA20
            - Volume features: vol_ma20, vol_ratio
            - Stochastic Oscillator (%K, %D): đà động lượng
            - Williams %R (14 kỳ): mức độ quá mua/bán
            - CCI (20 kỳ): chỉ số kênh hàng hóa
            - ROC (10 kỳ): tốc độ thay đổi giá
        """
        close = df['close']
        high = df['high']
        low = df['low']
        open_ = df['open']
        volume = df['volume']

        # --- Đặc trưng giá cơ bản ---
        # Log return: ln(close[t] / close[t-1]) - ổn định số học hơn % return
        df['log_return'] = np.log(close / close.shift(1))

        # Biên độ nến: (high - low) / close - đo độ biến động của nến
        df['price_range'] = (high - low) / close

        # Tỷ lệ thân nến: (close - open) / (high - low + epsilon) - nhận diện nến đặc trưng
        df['body_ratio'] = (close - open_) / (high - low + 1e-8)

        # Vị trí đóng cửa trong biên độ nến [0-1]: 1 = đóng ở đỉnh, 0 = đóng ở đáy
        df['close_position'] = (close - low) / (high - low + 1e-8)

        # --- RSI (Relative Strength Index) - 14 kỳ ---
        df['rsi_14'] = self._compute_rsi(close, period=14)

        # --- MACD (Moving Average Convergence/Divergence) ---
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        df['macd_line'] = ema_12 - ema_26
        df['macd_signal'] = df['macd_line'].ewm(span=9, adjust=False).mean()
        df['macd_histogram'] = df['macd_line'] - df['macd_signal']

        # Chuẩn hóa MACD theo giá để có tính so sánh xuyên thị trường
        df['macd_line_norm'] = df['macd_line'] / close
        df['macd_histogram_norm'] = df['macd_histogram'] / close

        # --- Bollinger Bands (20 kỳ, 2 độ lệch chuẩn) ---
        sma_20 = close.rolling(window=20).mean()
        std_20 = close.rolling(window=20).std()
        upper_band = sma_20 + 2 * std_20
        lower_band = sma_20 - 2 * std_20
        # %B: vị trí giá trong dải Bollinger [0-1], 0 = chạm lower, 1 = chạm upper
        df['bb_percent_b'] = (close - lower_band) / (upper_band - lower_band + 1e-8)
        # Bandwidth: độ rộng của dải Bollinger, chuẩn hóa theo SMA
        df['bb_bandwidth'] = (upper_band - lower_band) / (sma_20 + 1e-8)

        # --- ATR (Average True Range) - 14 kỳ ---
        df['atr_14'] = self._compute_atr(high, low, close, period=14)
        # ATR chuẩn hóa theo giá để so sánh được
        df['atr_14_norm'] = df['atr_14'] / close

        # --- Moving Averages ---
        df['sma_20'] = sma_20 / close - 1  # Độ lệch % so với SMA20
        df['sma_50'] = close.rolling(window=50).mean() / close - 1  # Độ lệch % so với SMA50
        df['ema_20'] = close.ewm(span=20, adjust=False).mean() / close - 1  # Độ lệch % so với EMA20

        # --- Chênh lệch MA để xác định xu hướng ---
        ema_20 = close.ewm(span=20, adjust=False).mean()
        sma_50 = close.rolling(window=50).mean()
        # Golden/Death Cross signal: ema20 > sma50 → xu hướng tăng
        df['ma_cross_signal'] = (ema_20 - sma_50) / (sma_50 + 1e-8)

        # --- Volume Features ---
        vol_ma_20 = volume.rolling(window=20).mean()
        df['vol_ratio'] = volume / (vol_ma_20 + 1e-8)  # Tỷ lệ volume so với trung bình

        # --- Stochastic Oscillator (%K và %D) ---
        low_14 = low.rolling(window=14).min()
        high_14 = high.rolling(window=14).max()
        df['stoch_k'] = 100 * (close - low_14) / (high_14 - low_14 + 1e-8)
        df['stoch_d'] = df['stoch_k'].rolling(window=3).mean()  # %D là SMA3 của %K

        # --- Williams %R (14 kỳ) ---
        # Giá trị âm từ -100 đến 0: gần 0 = quá mua, gần -100 = quá bán
        df['williams_r'] = -100 * (high_14 - close) / (high_14 - low_14 + 1e-8)

        # --- CCI (Commodity Channel Index) - 20 kỳ ---
        typical_price = (high + low + close) / 3
        sma_tp = typical_price.rolling(window=20).mean()
        mad = typical_price.rolling(window=20).apply(
            lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
        )
        df['cci_20'] = (typical_price - sma_tp) / (0.015 * mad + 1e-8)
        # Chuẩn hóa CCI về khoảng [-1, 1] để dễ học
        df['cci_20_norm'] = df['cci_20'] / 200.0

        # --- ROC (Rate of Change) - 10 kỳ ---
        # % thay đổi giá so với 10 kỳ trước: đo động lượng trung hạn
        df['roc_10'] = (close / close.shift(10) - 1) * 100

        # --- Momentum (độ trễ giá tuyệt đối) ---
        # So sánh giá hiện tại với N kỳ trước để nhận diện đà tăng/giảm
        df['momentum_5'] = close / close.shift(5) - 1
        df['momentum_20'] = close / close.shift(20) - 1
    
        return df

    def _compute_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        """
        Tính RSI theo công thức Wilder's Smoothed Moving Average.

        Công thức:
            delta = close[t] - close[t-1]
            gain = max(delta, 0), loss = max(-delta, 0)
            avg_gain = EWM(gain, alpha=1/period)
            avg_loss = EWM(loss, alpha=1/period)
            RS = avg_gain / avg_loss
            RSI = 100 - (100 / (1 + RS))
        """
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        # Sử dụng EWM với adjust=False để mô phỏng Wilder's smoothing
        avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()

        rs = avg_gain / (avg_loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        return rsi / 100.0  # Chuẩn hóa về [0, 1]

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
