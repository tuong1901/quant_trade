"""
=============================================================
MODULE: src/domain/models/tcn_lstm.py
MỤC ĐÍCH: Kiến trúc mạng lai TCN-LSTM bằng PyTorch
=============================================================

KIẾN TRÚC TỔNG QUAN:
    Input [B, T, F]
        ↓
    TCN (Temporal Convolutional Network)
      - N khối ResidualBlock với Causal + Dilated Convolution
      - Dilation tăng theo lũy thừa 2: 1, 2, 4, 8, 16, 32, 64, 128...
      - Receptive Field bao phủ toàn bộ sequence_length = 1000 nến
        ↓
    LSTM (Long Short-Term Memory)
      - Nhận feature maps từ TCN
      - Nắm bắt quan hệ tuyến tính và động lượng ngắn hạn
        ↓
    Linear + Softmax → [B, 3]  (phân phối xác suất 3 nhãn)

CÔNG THỨC TÍNH RECEPTIVE FIELD TCN:
    RF = 1 + (kernel_size - 1) * sum(2^i for i in range(n_layers))
    Với kernel_size=3, n_layers=8:
    RF = 1 + 2*(1+2+4+8+16+32+64+128) = 1 + 2*255 = 511  (1 vòng)
    2 vòng TCN (num_channels có 4 tầng × 2 = 8 lớp conv): RF ≈ 1022 > 1000 ✓
"""

import logging
import math
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  KHỐI TÍCH CHẬP NHÂN QUẢ CÓ ĐỆM (CHOMP1D)                          #
# ------------------------------------------------------------------ #

class Chomp1d(nn.Module):
    """
    Loại bỏ padding ở cuối chuỗi sau tích chập nhân quả.

    Giải thích:
        Để đảm bảo tính NHÂN QUẢ (causal), tích chập chỉ được nhìn
        về QUÁ KHỨ (không nhìn về tương lai). Kỹ thuật là pad bên trái
        (padding = dilation * (kernel_size - 1)) cây nến, sau đó cắt
        đúng số padding đó ở bên phải đầu ra.
        → Đảm bảo output[t] chỉ phụ thuộc vào input[0..t].
    """

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x có shape [B, C, T + chomp_size]
        # Cắt bỏ chomp_size phần tử cuối cùng ở chiều thời gian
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

    Tham số:
        n_inputs   (int): Số kênh đầu vào
        n_outputs  (int): Số kênh đầu ra
        kernel_size(int): Kích thước kernel tích chập
        stride     (int): Bước dịch chuyển (luôn = 1)
        dilation   (int): Hệ số giãn nở - khoảng cách giữa các phần tử kernel
                          Dilation = 2^i với i là chỉ số tầng
        padding    (int): Số padding bên trái = dilation * (kernel_size - 1)
                          Đảm bảo output có cùng độ dài với input (causal)
        dropout    (float): Tỷ lệ dropout sau mỗi lớp conv
    """

    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int,
                 stride: int, dilation: int, padding: int, dropout: float = 0.2):
        super().__init__()

        # --- Lớp tích chập giãn nở thứ nhất ---
        # weight_norm: chuẩn hóa weight giúp ổn định gradient và tốc độ hội tụ
        self.conv1 = weight_norm(nn.Conv1d(
            in_channels=n_inputs,
            out_channels=n_outputs,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,    # Pad bên trái (causal padding)
            dilation=dilation
        ))
        # Chomp loại bỏ padding thừa ở bên phải để giữ tính nhân quả
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # --- Lớp tích chập giãn nở thứ hai ---
        self.conv2 = weight_norm(nn.Conv1d(
            in_channels=n_outputs,
            out_channels=n_outputs,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation
        ))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # Chuỗi xử lý chính: conv → chomp → relu → dropout × 2
        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )

        # --- Kết nối dư (Downsample) ---
        # Nếu số kênh đầu vào ≠ đầu ra → cần 1x1 Conv để điều chỉnh kích thước
        # Nếu bằng nhau → kết nối đường tắt trực tiếp (identity mapping)
        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, kernel_size=1)
            if n_inputs != n_outputs else None
        )

        self.relu_out = nn.ReLU()
        self._init_weights()

    def _init_weights(self):
        """Khởi tạo trọng số theo phân phối chuẩn để ổn định huấn luyện."""
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C_in, T]
        output: [B, C_out, T]
        """
        out = self.net(x)

        # Kết nối dư: cộng shortcut vào đầu ra của lớp conv
        res = x if self.downsample is None else self.downsample(x)

        return self.relu_out(out + res)


# ------------------------------------------------------------------ #
#  MẠNG TCN (TEMPORAL CONVOLUTIONAL NETWORK)                          #
# ------------------------------------------------------------------ #

class TCNEncoder(nn.Module):
    """
    Toàn bộ mạng TCN gồm nhiều TemporalBlock xếp chồng.

    TÍNH TOÁN RECEPTIVE FIELD:
        Mỗi TemporalBlock với dilation=d và kernel_size=k đóng góp:
            field_contribution = (k - 1) * d * 2  (2 lớp conv trong 1 block)

        Receptive Field tổng = 1 + sum[(k-1)*d*2 for d in dilations]
        Với k=3, dilations=[1,2,4,8,16,32,64,128,...]:
            RF = 1 + 2*2*(1+2+4+8+16+32+64+128) = 1 + 4*255 = 1021 > 1000 ✓

        Số dilation cần thiết để RF ≥ sequence_length:
            Ta cần sum(2^i) ≥ (RF_target - 1) / (2*(k-1))
            Với RF_target=1000, k=3: sum ≥ 999/4 ≈ 250
            sum(2^i, i=0..7) = 255 ≥ 250 → cần ít nhất 8 lớp (dilation đến 128)

    Tham số:
        num_inputs   (int): Số đặc trưng đầu vào (num_features)
        num_channels (list[int]): Số kênh qua từng tầng TCN
                                  [32, 64, 128, 256] → 4 TemporalBlocks
        kernel_size  (int): Kích thước kernel tích chập (mặc định 3)
        dropout      (float): Tỷ lệ dropout
        sequence_length (int): Độ dài chuỗi đầu vào để tính và log RF
    """

    def __init__(self, num_inputs: int, num_channels: list,
                 kernel_size: int = 3, dropout: float = 0.2,
                 sequence_length: int = 1000):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size

        layers = []
        num_levels = len(num_channels)

        # ----------------------------------------------------------
        # TÍNH TOÁN VÀ PHÂN PHỐI HỆ SỐ GIÃN NỞ (DILATION)
        # ----------------------------------------------------------
        # Để Receptive Field bao phủ đủ sequence_length nến:
        #   RF = 1 + 2*(kernel_size-1) * sum(dilations)
        #   Với kernel_size=3: RF = 1 + 4 * sum(2^i)
        # Ta phân phối dilation đều qua tất cả num_levels tầng.
        # Nếu num_levels = 4 → mỗi tầng dùng 2 giá trị dilation liên tiếp.
        # Tổng dilation index: 0 → 2*num_levels - 1 = 0 → 7
        # → Dilations: 1, 2, 4, 8, 16, 32, 64, 128
        # RF = 1 + 4*(1+2+4+8+16+32+64+128) = 1 + 4*255 = 1021 ✓

        dilations = []
        for i in range(num_levels):
            # Mỗi TemporalBlock sử dụng dilation = 2^(2*i) tương đương
            # 2 lớp conv lần lượt: dilation[2i] và dilation[2i+1]
            # Ở đây TemporalBlock đã có 2 conv nên dilation cấp lũy thừa
            dilation = 2 ** i
            dilations.append(dilation)

        # Tính RF thực tế để log thông tin
        rf = 1 + 2 * (kernel_size - 1) * sum(dilations)
        logger.info(f"  TCNEncoder: {num_levels} tầng, dilations={dilations}")
        logger.info(f"  Receptive Field thực tế = {rf} nến "
                    f"(cần bao phủ {sequence_length} nến)")
        if rf < sequence_length:
            logger.warning(
                f"  CẢNH BÁO: RF={rf} < sequence_length={sequence_length}. "
                f"Tăng num_channels hoặc kernel_size để mở rộng RF!"
            )

        # ----------------------------------------------------------
        # XÂY DỰNG CÁC TEMPORAL BLOCKS
        # ----------------------------------------------------------
        for i in range(num_levels):
            dilation_size = dilations[i]

            # Số kênh đầu vào của tầng đầu tiên = num_inputs (số features)
            # Từ tầng thứ 2 trở đi = số kênh của tầng trước
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]

            # Padding nhân quả = dilation * (kernel_size - 1)
            # Padding này được áp dụng bên trái để không nhìn tương lai
            padding = dilation_size * (kernel_size - 1)

            layers.append(TemporalBlock(
                n_inputs=in_channels,
                n_outputs=out_channels,
                kernel_size=kernel_size,
                stride=1,
                dilation=dilation_size,
                padding=padding,
                dropout=dropout
            ))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, F] - Batch, Sequence Length, Num Features
        output: [B, T, C_last] - B, Sequence Length, Last Channel Dim
        """
        # PyTorch Conv1d yêu cầu [B, C, T] → transpose
        x = x.transpose(1, 2)          # [B, F, T]
        x = self.network(x)             # [B, C_last, T]
        x = x.transpose(1, 2)          # [B, T, C_last]
        return x


# ------------------------------------------------------------------ #
#  MẠNG LAI TCN-LSTM HOÀN CHỈNH                                       #
# ------------------------------------------------------------------ #

class TCNLSTMModel(nn.Module):
    """
    Mạng lai TCN-LSTM để dự đoán điểm đảo chiều BTC.

    Luồng dữ liệu:
        Input [B, T=1000, num_features]
            ↓ TCNEncoder
        TCN Output [B, T=1000, tcn_out_dim]  (tcn_out_dim = num_channels[-1])
            ↓ LSTM
        LSTM Output [B, T=1000, hidden_dim]
            ↓ Lấy hidden state cuối cùng
        Last Step [B, hidden_dim]
            ↓ Dropout + Linear
        Logits [B, num_classes=3]

    Tham số:
        num_features   (int): Số đặc trưng đầu vào từ FeatureCalculator
        num_classes    (int): Số lớp đầu ra (3: bình thường, đáy, đỉnh)
        tcn_channels   (list[int]): Cấu hình số kênh TCN
        kernel_size    (int): Kernel size TCN
        tcn_dropout    (float): Dropout trong TCN
        lstm_hidden    (int): Hidden size LSTM
        lstm_layers    (int): Số tầng LSTM
        lstm_dropout   (float): Dropout giữa các tầng LSTM
        sequence_length(int): Độ dài chuỗi (để tính RF)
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
        sequence_length: int = 1000
    ):
        super().__init__()

        if tcn_channels is None:
            tcn_channels = [32, 64, 128, 256]

        # --- Tầng TCN ---
        self.tcn = TCNEncoder(
            num_inputs=num_features,
            num_channels=tcn_channels,
            kernel_size=kernel_size,
            dropout=tcn_dropout,
            sequence_length=sequence_length
        )

        # Số kênh đầu ra của TCN = phần tử cuối của num_channels
        tcn_out_dim = tcn_channels[-1]

        # --- Tầng LSTM ---
        # Nhận feature maps từ TCN, nắm bắt quan hệ tuyến tính và
        # động lượng ngắn hạn của vài chục nến gần nhất
        self.lstm = nn.LSTM(
            input_size=tcn_out_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,       # Input: [B, T, C]
            dropout=lstm_dropout if lstm_layers > 1 else 0.0
        )

        # --- Tầng Dropout trước Linear ---
        self.dropout_out = nn.Dropout(p=0.3)

        # --- Tầng Đầu ra: Linear + dùng CrossEntropyLoss (tương đương Softmax) ---
        # CrossEntropyLoss trong PyTorch đã tích hợp LogSoftmax nên
        # KHÔNG cần thêm Softmax tại đây trong quá trình huấn luyện.
        # Khi inference: sẽ áp dụng Softmax để lấy xác suất.
        self.fc_out = nn.Linear(lstm_hidden, num_classes)

        # Ghi log kiến trúc
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"  TCNLSTMModel: num_features={num_features}, "
                    f"tcn_channels={tcn_channels}, lstm_hidden={lstm_hidden}")
        logger.info(f"  Tổng số tham số có thể học: {total_params:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Lượt truyền xuôi (Forward Pass).

        x: [B, T, num_features]
        returns: logits [B, num_classes]  (chưa qua Softmax)
        """
        # Bước 1: TCN trích xuất đặc trưng thời gian
        tcn_out = self.tcn(x)           # [B, T, tcn_out_dim]

        # Bước 2: LSTM nắm bắt động lượng ngắn hạn
        lstm_out, _ = self.lstm(tcn_out)  # [B, T, lstm_hidden]

        # Bước 3: Lấy hidden state của bước thời gian CUỐI CÙNG
        # Đây là vector tóm tắt toàn bộ thông tin chuỗi 1000 nến
        last_step = lstm_out[:, -1, :]  # [B, lstm_hidden]

        # Bước 4: Dropout regularization
        out = self.dropout_out(last_step)

        # Bước 5: Linear projection → logits
        logits = self.fc_out(out)       # [B, num_classes]

        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Dự đoán và trả về phân phối xác suất (có Softmax).
        Dùng khi inference hoặc ensemble voting.

        x: [B, T, num_features]
        returns: probabilities [B, num_classes]  (sum = 1 trên dim=-1)
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


# ------------------------------------------------------------------ #
#  FACTORY FUNCTION - Tạo mô hình từ file config                      #
# ------------------------------------------------------------------ #

def build_model_from_config(cfg: dict, num_features: int) -> TCNLSTMModel:
    """
    Khởi tạo TCNLSTMModel từ dict cấu hình YAML.

    Tham số:
        cfg         (dict): Dict được load từ model_config.yaml
        num_features(int) : Số cột feature từ FeatureCalculator

    Trả về:
        TCNLSTMModel đã khởi tạo, chưa có trọng số huấn luyện
    """
    model_cfg = cfg['model']
    tcn_cfg = model_cfg['tcn']
    lstm_cfg = model_cfg['lstm']

    model = TCNLSTMModel(
        num_features=num_features,
        num_classes=model_cfg['num_classes'],
        tcn_channels=tcn_cfg['num_channels'],
        kernel_size=tcn_cfg['kernel_size'],
        tcn_dropout=tcn_cfg['dropout'],
        lstm_hidden=lstm_cfg['hidden_dim'],
        lstm_layers=lstm_cfg['num_layers'],
        lstm_dropout=lstm_cfg.get('dropout', 0.0),
        sequence_length=cfg['data']['sequence_length']
    )
    return model
