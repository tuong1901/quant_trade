"""
=============================================================
MODULE: src/domain/models/tft_model.py
MỤC ĐÍCH: Temporal Fusion Transformer (TFT) với Multi-Task output
=============================================================

KIẾN TRÚC RÚT GỌN:
    Input [B, T, num_features]
        ↓
    Variable Selection (Gated Residual Network per feature)
        ↓
    LSTM Encoder (học temporal pattern)
        ↓
    Multi-Head Self-Attention (học mối quan hệ time-step xa)
        ↓
    Position-wise Feed-Forward + Gating
        ↓ output [B, d_model]
    ┌─────────────────┐    ┌─────────────────────┐
    │  Direction Head │    │    Barrier Head      │
    └─────────────────┘    └─────────────────────┘

THAM KHẢO: Lim et al. (2019) "Temporal Fusion Transformers for Interpretable
           Multi-horizon Time Series Forecasting" (arXiv:1912.09363)

GHI CHÚ: Phiên bản này là TFT tùy chỉnh cho bài toán phân loại + hồi quy.
         Không phụ thuộc thư viện pytorch-forecasting.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  GATED RESIDUAL NETWORK (GRN)                                        #
# ------------------------------------------------------------------ #

class GatedResidualNetwork(nn.Module):
    """
    Mạng hồi quy có cổng (Gated Residual Network) — Khối cơ bản của TFT.

    GRN(a, c=None):
        η_1 = ELU(W_1 a + b_1 + (W_c c nếu c != None))
        η_2 = W_2 η_1 + b_2
        output = LayerNorm(a + GLU(η_2))   # Gated Linear Unit + Residual
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 dropout: float = 0.1, context_dim: Optional[int] = None):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Projection nếu input_dim != output_dim
        self.skip_proj = (
            nn.Linear(input_dim, output_dim, bias=False)
            if input_dim != output_dim else nn.Identity()
        )

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_ctx = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim else None
        self.fc2 = nn.Linear(hidden_dim, output_dim * 2)  # *2 cho GLU
        self.ln = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = self.skip_proj(x)

        η = self.fc1(x)
        if context is not None and self.fc_ctx is not None:
            η = η + self.fc_ctx(context)
        η = F.elu(η)

        η2 = self.fc2(self.dropout(η))  # [B, T, output_dim * 2]
        # Gated Linear Unit (GLU)
        value, gate = η2.chunk(2, dim=-1)
        gated = value * torch.sigmoid(gate)

        return self.ln(residual + gated)


# ------------------------------------------------------------------ #
#  VARIABLE SELECTION NETWORK (VSN)                                    #
# ------------------------------------------------------------------ #

class VariableSelectionNetwork(nn.Module):
    """
    Chọn lọc đặc trưng quan trọng cho từng bước thời gian.

    Input:  [B, T, num_features]
    Output: [B, T, d_model] — đặc trưng tổng hợp đã chọn lọc
    """

    def __init__(self, num_features: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        # GRN riêng cho từng đặc trưng
        self.feature_grns = nn.ModuleList([
            GatedResidualNetwork(1, d_model, d_model, dropout)
            for _ in range(num_features)
        ])
        # GRN để tính softmax weight
        self.weight_grn = GatedResidualNetwork(num_features, d_model, num_features, dropout)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, num_features]"""
        B, T, F = x.shape

        # Xử lý từng đặc trưng qua GRN riêng
        feat_outputs = []
        for i, grn in enumerate(self.feature_grns):
            fi = x[:, :, i:i+1]            # [B, T, 1]
            feat_outputs.append(grn(fi))    # [B, T, d_model]
        stacked = torch.stack(feat_outputs, dim=-2)  # [B, T, F, d_model]

        # Tính softmax weights
        weights = self.softmax(self.weight_grn(x))   # [B, T, F]
        weights = weights.unsqueeze(-1)               # [B, T, F, 1]

        # Tổng hợp có trọng số
        combined = (stacked * weights).sum(dim=-2)    # [B, T, d_model]
        return combined


# ------------------------------------------------------------------ #
#  TEMPORAL FUSION TRANSFORMER                                         #
# ------------------------------------------------------------------ #

class TemporalFusionTransformer(nn.Module):
    """
    Temporal Fusion Transformer cho Multi-Task trading.

    Tham số:
        num_features (int)   : Số đặc trưng đầu vào
        d_model      (int)   : Kích thước embedding nội bộ
        lstm_hidden  (int)   : Kích thước hidden state LSTM encoder
        lstm_layers  (int)   : Số tầng LSTM
        n_heads      (int)   : Số đầu Attention
        dropout      (float) : Tỷ lệ Dropout
        dir_hidden   (int)   : Hidden dim cho Direction Head
        bar_hidden   (int)   : Hidden dim cho Barrier Head
        num_classes  (int)   : Số lớp phân loại
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 128,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        dir_hidden: int = 128,
        dir_dropout: float = 0.3,
        bar_hidden: int = 64,
        bar_dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.d_model = d_model

        # 1. Variable Selection
        self.vsn = VariableSelectionNetwork(num_features, d_model, dropout)

        # 2. LSTM Encoder (local temporal processing)
        self.lstm_encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.lstm_proj = nn.Linear(lstm_hidden, d_model)
        self.gating_after_lstm = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # 3. Multi-Head Self-Attention (long-range dependencies)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.gating_after_attn = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # 4. Position-wise FFN
        self.ffn = GatedResidualNetwork(d_model, d_model * 4, d_model, dropout)

        # 5. Pooling (lấy trung bình các bước thời gian)
        self.final_ln = nn.LayerNorm(d_model)

        # Direction Head
        self.direction_head = nn.Sequential(
            nn.Linear(d_model, dir_hidden),
            nn.LayerNorm(dir_hidden),
            nn.ReLU(),
            nn.Dropout(dir_dropout),
            nn.Linear(dir_hidden, num_classes),
        )

        # Barrier Head
        self.barrier_head = nn.Sequential(
            nn.Linear(d_model, bar_hidden),
            nn.LayerNorm(bar_hidden),
            nn.ReLU(),
            nn.Dropout(bar_dropout),
            nn.Linear(bar_hidden, 2),
            nn.Softplus(),
        )

        logger.info(
            f"TemporalFusionTransformer khởi tạo: features={num_features}, "
            f"d_model={d_model}, lstm_hidden={lstm_hidden}, n_heads={n_heads}"
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Tham số:
            x: [B, T, num_features]
        Trả về:
            dict với 'direction_logits' [B, num_classes] và 'barrier_pred' [B, 2]
        """
        # 1. Variable Selection
        vsn_out = self.vsn(x)                  # [B, T, d_model]

        # 2. LSTM Encoding
        lstm_out, _ = self.lstm_encoder(vsn_out)               # [B, T, lstm_hidden]
        lstm_proj = self.lstm_proj(lstm_out)                   # [B, T, d_model]
        gated_lstm = self.gating_after_lstm(lstm_proj)         # [B, T, d_model]

        # 3. Self-Attention
        attn_out, _ = self.attention(gated_lstm, gated_lstm, gated_lstm)  # [B, T, d_model]
        gated_attn = self.gating_after_attn(attn_out)          # [B, T, d_model]

        # 4. FFN
        ffn_out = self.ffn(gated_attn)                         # [B, T, d_model]

        # 5. Aggregate — lấy token cuối (quan trọng nhất cho dự báo điểm)
        pooled = self.final_ln(ffn_out[:, -1, :])              # [B, d_model]

        direction_logits = self.direction_head(pooled)          # [B, num_classes]
        barrier_pred = self.barrier_head(pooled)                # [B, 2]

        return {
            'direction_logits': direction_logits,
            'barrier_pred': barrier_pred,
        }

    def predict_signal(
        self,
        x: torch.Tensor,
        current_price: float,
        confidence_threshold: float = 0.55,
    ) -> Dict:
        """Suy luận tín hiệu giao dịch (cùng API với TCN-LSTM)."""
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            probs = torch.softmax(output['direction_logits'], dim=-1)
            confidence, direction = probs.max(dim=-1)
            direction = direction.item()
            confidence = confidence.item()
            alpha_up, alpha_down = (
                output['barrier_pred'][0, 0].item(),
                output['barrier_pred'][0, 1].item(),
            )

        tp_price, sl_price = None, None
        if confidence >= confidence_threshold:
            if direction == 1:
                tp_price = current_price * (1 + alpha_up)
                sl_price = current_price * (1 - alpha_down)
            elif direction == 2:
                tp_price = current_price * (1 - alpha_up)
                sl_price = current_price * (1 + alpha_down)

        return {
            'direction': direction,
            'confidence': confidence,
            'alpha_up': alpha_up,
            'alpha_down': alpha_down,
            'tp_price': tp_price,
            'sl_price': sl_price,
        }


def build_tft_from_config(cfg: dict, num_features: int) -> TemporalFusionTransformer:
    """Factory function tạo TFT từ config YAML."""
    tft_cfg = cfg.get('tft_model', {})
    dir_head_cfg = cfg.get('model', {}).get('direction_head', {})
    bar_head_cfg = cfg.get('model', {}).get('barrier_head', {})
    num_classes = cfg.get('model', {}).get('num_classes', 3)

    model = TemporalFusionTransformer(
        num_features=num_features,
        d_model=tft_cfg.get('d_model', 128),
        lstm_hidden=tft_cfg.get('lstm_hidden', 128),
        lstm_layers=tft_cfg.get('lstm_layers', 2),
        n_heads=tft_cfg.get('n_heads', 4),
        dropout=tft_cfg.get('dropout', 0.1),
        dir_hidden=dir_head_cfg.get('hidden_dim', 128),
        dir_dropout=dir_head_cfg.get('dropout', 0.3),
        bar_hidden=bar_head_cfg.get('hidden_dim', 64),
        bar_dropout=bar_head_cfg.get('dropout', 0.2),
        num_classes=num_classes,
    )
    return model
