"""
=============================================================
MODULE: src/domain/models/tcn_lstm.py
MỤC ĐÍCH: Kiến trúc Multi-Task Learning TCN-LSTM bằng PyTorch
=============================================================

KIẾN TRÚC TỔNG QUAN (Multi-Task Learning):

    Input [B, T=1000, num_features]
        ↓
    ┌─────────────────────────────────────────────┐
    │         SHARED BACKBONE (Dùng chung)         │
    │  TCNEncoder → LSTM → last_step [B, lstm_hid] │
    └─────────────────────────────────────────────┘
        ↓                           ↓
    ┌─────────────────┐    ┌─────────────────────┐
    │  Direction Head │    │    Barrier Head      │
    │  (Classification│    │    (Regression)      │
    │  Linear→ReLU    │    │  Linear→ReLU         │
    │  Dropout        │    │  Dropout             │
    │  Linear → 3     │    │  Linear → 2          │
    │  (0=Hold,       │    │  Softplus (>0)       │
    │   1=Long,       │    │  [alpha_up,          │
    │   2=Short)      │    │   alpha_down]        │
    └─────────────────┘    └─────────────────────┘
        ↓                           ↓
  direction_logits [B,3]      barrier_pred [B,2]
  Softmax khi inference       alpha_up, alpha_down

MAPPING SANG LỆNH THỰC TẾ (xem method predict_signal):
    direction=1 (Long)  + confidence >= threshold:
        tp_price = current_price * (1 + alpha_up)
        sl_price = current_price * (1 - alpha_down)
        → Đặt lệnh BUY

    direction=2 (Short) + confidence >= threshold:
        tp_price = current_price * (1 - alpha_up)
        sl_price = current_price * (1 + alpha_down)
        → Đặt lệnh SELL

    direction=0 (Hold):
        → Không vào lệnh

LIÊN KẾT:
    - Loss: src/domain/models/loss.py  → MultiTaskTradingLoss
    - Config: config/model_config.yaml → model.direction_head, model.barrier_head
    - Pipeline: src/application/train_pipeline.py → TrainPipeline._train_model()
"""

import logging
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
from typing import Dict, Optional

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  KHỐI TÍCH CHẬP NHÂN QUẢ CÓ ĐỆM (CHOMP1D)                          #
# ------------------------------------------------------------------ #

class Chomp1d(nn.Module):
    """
    Loại bỏ padding ở cuối chuỗi sau tích chập nhân quả.

    Để đảm bảo tính NHÂN QUẢ (causal), tích chập chỉ được nhìn
    về QUÁ KHỨ (không nhìn về tương lai). Kỹ thuật: pad bên trái
    (padding = dilation * (kernel_size - 1)) nến, sau đó cắt
    đúng số padding đó ở bên phải đầu ra.
    → Đảm bảo output[t] chỉ phụ thuộc vào input[0..t].
    """

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x có shape [B, C, T + chomp_size]
        return x[:, :, :-self.chomp_size].contiguous()


# ------------------------------------------------------------------ #
#  KHỐI TCN CÓ KẾT NỐI DƯ (TEMPORAL BLOCK)                           #
# ------------------------------------------------------------------ #

class TemporalBlock(nn.Module):
    """
    Một khối TCN gồm 2 lớp tích chập giãn nở + kết nối dư (Residual).

    Cấu trúc:
        Input
          ├──→ Conv1d(dilation) → Chomp → ReLU → Dropout
          │         ↓
          │    Conv1d(dilation) → Chomp → ReLU → Dropout → Output_Conv
          │         ↓
          └──→ [1x1 Conv nếu in_channels ≠ out_channels]
                    ↓
               ReLU(Output_Conv + Residual)
    """

    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int,
                 stride: int, dilation: int, padding: int, dropout: float = 0.2):
        super().__init__()

        # Lớp tích chập giãn nở thứ nhất
        self.conv1 = weight_norm(nn.Conv1d(
            in_channels=n_inputs, out_channels=n_outputs,
            kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation
        ))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # Lớp tích chập giãn nở thứ hai
        self.conv2 = weight_norm(nn.Conv1d(
            in_channels=n_outputs, out_channels=n_outputs,
            kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation
        ))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )

        # Kết nối dư (Downsample) nếu số kênh thay đổi
        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, kernel_size=1)
            if n_inputs != n_outputs else None
        )
        self.relu_out = nn.ReLU()
        self._init_weights()

    def _init_weights(self):
        """Khởi tạo trọng số theo phân phối chuẩn."""
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C_in, T] → output: [B, C_out, T]"""
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu_out(out + res)


# ------------------------------------------------------------------ #
#  MẠNG TCN (TEMPORAL CONVOLUTIONAL NETWORK)                          #
# ------------------------------------------------------------------ #

class TCNEncoder(nn.Module):
    """
    Toàn bộ mạng TCN gồm nhiều TemporalBlock xếp chồng.
    Đây là phần đầu của Shared Backbone trong kiến trúc MTL.

    Receptive Field:
        RF = 1 + 2 * (kernel_size - 1) * sum(dilations)
        Với k=3, dilations=[1,2,4,8,...]: bao phủ đủ sequence_length
    """

    def __init__(self, num_inputs: int, num_channels: list,
                 kernel_size: int = 3, dropout: float = 0.2,
                 sequence_length: int = 1000):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size

        layers = []
        num_levels = len(num_channels)
        dilations = [2 ** i for i in range(num_levels)]

        # Tính và log Receptive Field
        rf = 1 + 2 * (kernel_size - 1) * sum(dilations)
        logger.info(f"  TCNEncoder: {num_levels} tầng, dilations={dilations}")
        logger.info(f"  Receptive Field = {rf} nến (cần ≥ {sequence_length})")
        if rf < sequence_length:
            logger.warning(
                f"  CẢNH BÁO: RF={rf} < sequence_length={sequence_length}. "
                f"Tăng num_channels hoặc kernel_size để mở rộng RF!"
            )

        for i in range(num_levels):
            dilation_size = dilations[i]
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            padding = dilation_size * (kernel_size - 1)

            layers.append(TemporalBlock(
                n_inputs=in_channels, n_outputs=out_channels,
                kernel_size=kernel_size, stride=1,
                dilation=dilation_size, padding=padding, dropout=dropout
            ))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, F] → output: [B, T, C_last]
        PyTorch Conv1d yêu cầu [B, C, T] → transpose đầu vào và đầu ra
        """
        x = x.transpose(1, 2)      # [B, F, T]
        x = self.network(x)         # [B, C_last, T]
        x = x.transpose(1, 2)      # [B, T, C_last]
        return x


# ------------------------------------------------------------------ #
#  MẠNG MULTI-TASK TCN-LSTM HOÀN CHỈNH                                #
# ------------------------------------------------------------------ #

class MultiTaskTCNLSTM(nn.Module):
    """
    Mạng Multi-Task Learning TCN-LSTM cho dự đoán đảo chiều BTC.

    Kiến trúc:
        1. Shared Backbone: TCNEncoder + LSTM
           → Trích xuất shared features đại diện cho toàn bộ chuỗi 1000 nến
        2. Direction Head (Classification):
           → Phân loại 3 lớp: 0=Hold, 1=Long, 2=Short
           → Dùng Focal Loss + False Negative Penalty
        3. Barrier Head (Regression):
           → Dự đoán 2 giá trị: alpha_up (TP width), alpha_down (SL width)
           → Softplus đảm bảo output > 0 (không thể có rào cản âm)
           → Dùng Huber Loss

    Tham số:
        num_features      (int)      : Số đặc trưng đầu vào từ FeatureCalculator
        num_classes       (int)      : Số lớp phân loại direction (mặc định 3)
        tcn_channels      (list[int]): Cấu hình số kênh TCN
        kernel_size       (int)      : Kernel size TCN
        tcn_dropout       (float)    : Dropout trong TCN
        lstm_hidden       (int)      : Hidden size LSTM (shared)
        lstm_layers       (int)      : Số tầng LSTM
        lstm_dropout      (float)    : Dropout giữa các tầng LSTM
        dir_head_hidden   (int)      : Hidden dim của Direction Head
        dir_head_dropout  (float)    : Dropout Direction Head
        bar_head_hidden   (int)      : Hidden dim của Barrier Head
        bar_head_dropout  (float)    : Dropout Barrier Head
        sequence_length   (int)      : Độ dài chuỗi (để tính RF)
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int = 3,
        tcn_channels: list = None,
        kernel_size: int = 3,
        tcn_dropout: float = 0.2,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        lstm_dropout: float = 0.0,
        dir_head_hidden: int = 128,
        dir_head_dropout: float = 0.3,
        bar_head_hidden: int = 64,
        bar_head_dropout: float = 0.2,
        sequence_length: int = 1000,
    ):
        super().__init__()

        if tcn_channels is None:
            tcn_channels = [32, 64, 128, 256]

        # ====================================================
        # SHARED BACKBONE: TCN + LSTM
        # ====================================================

        # Tầng TCN: trích xuất đặc trưng thời gian cục bộ với Causal Dilated Conv
        self.tcn = TCNEncoder(
            num_inputs=num_features,
            num_channels=tcn_channels,
            kernel_size=kernel_size,
            dropout=tcn_dropout,
            sequence_length=sequence_length
        )
        tcn_out_dim = tcn_channels[-1]

        # Tầng LSTM: nắm bắt quan hệ tuần tự dài hạn từ output của TCN
        self.lstm = nn.LSTM(
            input_size=tcn_out_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0
        )

        # ====================================================
        # DIRECTION HEAD (Classification Task)
        # ====================================================
        # Phân loại 3 lớp: Hold (0), Long (1), Short (2)
        # Cấu trúc: Linear → BatchNorm → ReLU → Dropout → Linear → logits
        self.direction_head = nn.Sequential(
            nn.Linear(lstm_hidden, dir_head_hidden),
            nn.BatchNorm1d(dir_head_hidden),    # Ổn định quá trình huấn luyện
            nn.ReLU(),
            nn.Dropout(dir_head_dropout),
            nn.Linear(dir_head_hidden, num_classes)
            # Không có Softmax: CrossEntropyLoss đã tích hợp LogSoftmax
        )

        # ====================================================
        # BARRIER HEAD (Regression Task)
        # ====================================================
        # Dự đoán 2 giá trị dương: alpha_up (TP), alpha_down (SL)
        # Cấu trúc: Linear → ReLU → Dropout → Linear → Softplus
        # Softplus: f(x) = log(1 + e^x) → đảm bảo output > 0 (rào cản luôn dương)
        self.barrier_fc = nn.Sequential(
            nn.Linear(lstm_hidden, bar_head_hidden),
            nn.ReLU(),
            nn.Dropout(bar_head_dropout),
            nn.Linear(bar_head_hidden, 2)
            # Softplus được áp dụng riêng để dễ debug giá trị trước activation
        )
        # Softplus activation cho Barrier Head output
        self.softplus = nn.Softplus(beta=10)    # beta cao → gần giống ReLU hơn

        # Ghi log tổng số tham số
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"  MultiTaskTCNLSTM: features={num_features}, "
            f"tcn={tcn_channels}, lstm_hid={lstm_hidden}, "
            f"dir_hid={dir_head_hidden}, bar_hid={bar_head_hidden}"
        )
        logger.info(f"  Tổng tham số có thể học: {total_params:,}")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Lượt truyền xuôi (Forward Pass) — Multi-Task Output.

        Luồng dữ liệu:
            x [B, T, F]
              ↓ TCNEncoder
            tcn_out [B, T, tcn_out_dim]
              ↓ LSTM
            lstm_out [B, T, lstm_hidden]
              ↓ Lấy hidden state cuối cùng
            shared [B, lstm_hidden]
              ├── Direction Head → direction_logits [B, 3]
              └── Barrier Head  → barrier_pred [B, 2]  (Softplus, >0)

        Tham số:
            x: FloatTensor [B, T, num_features]

        Trả về:
            dict với 2 key:
                'direction_logits' (Tensor [B, 3]):
                    Logits chưa qua Softmax. Dùng với CrossEntropyLoss khi train,
                    và torch.softmax() khi inference để lấy xác suất.
                'barrier_pred' (Tensor [B, 2]):
                    [alpha_up, alpha_down] — đã qua Softplus (luôn > 0).
                    Đại diện cho tỷ lệ % độ rộng TP và SL.
        """
        # ---- Shared Backbone ----
        # Bước 1: TCN trích xuất đặc trưng thời gian
        tcn_out = self.tcn(x)                   # [B, T, tcn_out_dim]

        # Bước 2: LSTM nắm bắt động lượng ngắn hạn
        lstm_out, _ = self.lstm(tcn_out)         # [B, T, lstm_hidden]

        # Bước 3: Lấy hidden state của bước thời gian CUỐI CÙNG
        # Đây là vector tóm tắt toàn bộ thông tin chuỗi 1000 nến
        shared = lstm_out[:, -1, :]              # [B, lstm_hidden]

        # ---- Direction Head ----
        # Bước 4a: Phân loại hướng (Hold/Long/Short)
        direction_logits = self.direction_head(shared)   # [B, 3]

        # ---- Barrier Head ----
        # Bước 4b: Hồi quy độ rộng rào cản (TP và SL)
        barrier_raw = self.barrier_fc(shared)    # [B, 2]   (giá trị thô, có thể âm)
        barrier_pred = self.softplus(barrier_raw)         # [B, 2]   (luôn > 0)

        return {
            'direction_logits': direction_logits,   # [B, num_classes]
            'barrier_pred': barrier_pred,            # [B, 2]: [alpha_up, alpha_down]
        }

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Dự đoán phân phối xác suất direction (có Softmax).
        Dùng khi inference hoặc ensemble voting.

        Trả về: probabilities [B, num_classes] (sum = 1 trên dim=-1)
        """
        output = self.forward(x)
        return torch.softmax(output['direction_logits'], dim=-1)

    def predict_signal(
        self,
        x: torch.Tensor,
        current_price: float,
        confidence_threshold: float = 0.55
    ) -> Dict:
        """
        Dự đoán tín hiệu giao dịch đầy đủ từ dữ liệu thị trường.

        Mục đích:
            Đây là interface chính để mapping output của model thành
            lệnh Long/Short/Hold thực tế trên thị trường.

        Thuật toán:
            1. Tính phân phối xác suất direction bằng Softmax
            2. Lấy direction = argmax(probs), confidence = max(probs)
            3. Nếu confidence < threshold → Hold (không đủ chắc chắn)
            4. Nếu Long  (direction=1): TP = price*(1+alpha_up), SL = price*(1-alpha_down)
            5. Nếu Short (direction=2): TP = price*(1-alpha_up), SL = price*(1+alpha_down)

        Tham số:
            x                    : Input tensor [1, T, F] (1 sample)
            current_price        : Giá đóng cửa hiện tại của BTC
            confidence_threshold : Ngưỡng xác suất tối thiểu để vào lệnh

        Trả về:
            dict:
                'signal'      (str)   : 'LONG', 'SHORT', hoặc 'HOLD'
                'confidence'  (float) : Xác suất cao nhất của direction
                'direction'   (int)   : 0, 1, hoặc 2
                'alpha_up'    (float) : Chiều rộng TP (% so với giá hiện tại)
                'alpha_down'  (float) : Chiều rộng SL (% so với giá hiện tại)
                'tp_price'    (float) : Giá Take Profit tuyệt đối
                'sl_price'    (float) : Giá Stop Loss tuyệt đối
                'probs'       (list)  : [P(Hold), P(Long), P(Short)]
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            probs = torch.softmax(output['direction_logits'], dim=-1)   # [1, 3]
            direction = int(probs.argmax(dim=-1).item())
            confidence = float(probs.max(dim=-1).values.item())

            # Lấy giá trị barrier (alpha_up, alpha_down)
            alpha_up   = float(output['barrier_pred'][0, 0].item())
            alpha_down = float(output['barrier_pred'][0, 1].item())

        # ----------------------------------------------------------
        # Mapping direction + confidence → tín hiệu giao dịch thực
        # ----------------------------------------------------------
        if confidence < confidence_threshold:
            # Không đủ tin cậy → giữ nguyên, không vào lệnh
            signal = 'HOLD'
            tp_price = current_price
            sl_price = current_price

        elif direction == 1:  # Long: dự đoán giá sẽ tăng
            signal = 'LONG'
            # TP cao hơn giá hiện tại theo alpha_up
            tp_price = current_price * (1.0 + alpha_up)
            # SL thấp hơn giá hiện tại theo alpha_down
            sl_price = current_price * (1.0 - alpha_down)

        elif direction == 2:  # Short: dự đoán giá sẽ giảm
            signal = 'SHORT'
            # TP thấp hơn giá hiện tại theo alpha_up (giá giảm là lãi)
            tp_price = current_price * (1.0 - alpha_up)
            # SL cao hơn giá hiện tại theo alpha_down (giá tăng là lỗ)
            sl_price = current_price * (1.0 + alpha_down)

        else:  # Hold
            signal = 'HOLD'
            tp_price = current_price
            sl_price = current_price

        return {
            'signal':     signal,
            'confidence': confidence,
            'direction':  direction,
            'alpha_up':   alpha_up,
            'alpha_down': alpha_down,
            'tp_price':   tp_price,
            'sl_price':   sl_price,
            'probs':      probs[0].tolist(),   # [P(Hold), P(Long), P(Short)]
        }


# ------------------------------------------------------------------ #
#  FACTORY FUNCTION - Tạo mô hình từ file config                      #
# ------------------------------------------------------------------ #

def build_model_from_config(cfg: dict, num_features: int) -> MultiTaskTCNLSTM:
    """
    Khởi tạo MultiTaskTCNLSTM từ dict cấu hình YAML.

    Tham số:
        cfg         (dict): Dict được load từ model_config.yaml
        num_features(int) : Số cột feature từ FeatureCalculator

    Trả về:
        MultiTaskTCNLSTM đã khởi tạo, chưa có trọng số huấn luyện

    Config keys được đọc:
        model.tcn.num_channels         → tcn_channels
        model.tcn.kernel_size          → kernel_size
        model.tcn.dropout              → tcn_dropout
        model.lstm.hidden_dim          → lstm_hidden
        model.lstm.num_layers          → lstm_layers
        model.lstm.dropout             → lstm_dropout
        model.direction_head.hidden_dim → dir_head_hidden
        model.direction_head.dropout    → dir_head_dropout
        model.barrier_head.hidden_dim   → bar_head_hidden
        model.barrier_head.dropout      → bar_head_dropout
        data.sequence_length           → sequence_length
    """
    model_cfg = cfg['model']
    tcn_cfg   = model_cfg['tcn']
    lstm_cfg  = model_cfg['lstm']
    dir_cfg   = model_cfg.get('direction_head', {})
    bar_cfg   = model_cfg.get('barrier_head', {})

    model = MultiTaskTCNLSTM(
        num_features=num_features,
        num_classes=model_cfg.get('num_classes', 3),
        tcn_channels=tcn_cfg['num_channels'],
        kernel_size=tcn_cfg['kernel_size'],
        tcn_dropout=tcn_cfg['dropout'],
        lstm_hidden=lstm_cfg['hidden_dim'],
        lstm_layers=lstm_cfg['num_layers'],
        lstm_dropout=lstm_cfg.get('dropout', 0.0),
        dir_head_hidden=dir_cfg.get('hidden_dim', 128),
        dir_head_dropout=dir_cfg.get('dropout', 0.3),
        bar_head_hidden=bar_cfg.get('hidden_dim', 64),
        bar_head_dropout=bar_cfg.get('dropout', 0.2),
        sequence_length=cfg['data']['sequence_length'],
    )
    return model
"""
"""  # noqa: E501
"""
Alias ngược để tương thích với code cũ (nếu có nơi nào import TCNLSTMModel)
"""
TCNLSTMModel = MultiTaskTCNLSTM
