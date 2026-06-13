"""
=============================================================
MODULE: src/domain/models/lstm_model.py
MỤC ĐÍCH: Mô hình LSTM thuần (Standalone LSTM) với Multi-Task output
=============================================================

KIẾN TRÚC:
    Input [B, T, num_features]
        ↓
    LSTM (num_layers, hidden_dim, dropout)
        ↓ last step [B, hidden_dim]
    ┌─────────────────┐    ┌─────────────────────┐
    │  Direction Head │    │    Barrier Head      │
    │  Linear→BN→ReLU │    │  Linear→BN→ReLU     │
    │  Dropout        │    │  Dropout             │
    │  Linear → 3     │    │  Linear → 2          │
    └─────────────────┘    └─────────────────────┘

GHI CHÚ: Cùng output format với MultiTaskTCNLSTM để tương thích pipeline.
"""

import logging
import torch
import torch.nn as nn
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class StandaloneLSTM(nn.Module):
    """
    LSTM thuần không qua tầng TCN.

    Tham số:
        num_features (int)   : Số đặc trưng đầu vào
        hidden_dim   (int)   : Số chiều hidden state LSTM
        num_layers   (int)   : Số tầng LSTM xếp chồng
        lstm_dropout (float) : Dropout giữa các tầng LSTM (chỉ khi num_layers > 1)
        dir_hidden   (int)   : Số nơ-ron hidden layer của Direction Head
        dir_dropout  (float) : Dropout trong Direction Head
        bar_hidden   (int)   : Số nơ-ron hidden layer của Barrier Head
        bar_dropout  (float) : Dropout trong Barrier Head
        num_classes  (int)   : Số lớp phân loại (mặc định 3: Hold/Long/Short)
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        lstm_dropout: float = 0.2,
        dir_hidden: int = 128,
        dir_dropout: float = 0.3,
        bar_hidden: int = 64,
        bar_dropout: float = 0.2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
        )

        # Direction Head
        self.direction_head = nn.Sequential(
            nn.Linear(hidden_dim, dir_hidden),
            nn.BatchNorm1d(dir_hidden),
            nn.ReLU(),
            nn.Dropout(dir_dropout),
            nn.Linear(dir_hidden, num_classes),
        )

        # Barrier Head
        self.barrier_head = nn.Sequential(
            nn.Linear(hidden_dim, bar_hidden),
            nn.BatchNorm1d(bar_hidden),
            nn.ReLU(),
            nn.Dropout(bar_dropout),
            nn.Linear(bar_hidden, 2),
            nn.Softplus(),  # Đảm bảo output > 0
        )

        logger.info(
            f"StandaloneLSTM khởi tạo: features={num_features}, "
            f"hidden={hidden_dim}, layers={num_layers}"
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Tham số:
            x: [B, T, num_features]
        Trả về:
            dict với 'direction_logits' [B, 3] và 'barrier_pred' [B, 2]
        """
        # LSTM — lấy output của bước cuối
        lstm_out, _ = self.lstm(x)           # [B, T, hidden_dim]
        last_step = lstm_out[:, -1, :]       # [B, hidden_dim]

        direction_logits = self.direction_head(last_step)   # [B, 3]
        barrier_pred = self.barrier_head(last_step)         # [B, 2]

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
        """
        Suy luận tín hiệu giao dịch từ input thô.

        Trả về:
            dict {'direction': int, 'confidence': float,
                  'tp_price': float, 'sl_price': float}
        """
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


def build_lstm_from_config(cfg: dict, num_features: int) -> StandaloneLSTM:
    """Factory function tạo StandaloneLSTM từ config YAML."""
    lstm_cfg = cfg.get('lstm_model', {})
    dir_head_cfg = cfg.get('model', {}).get('direction_head', {})
    bar_head_cfg = cfg.get('model', {}).get('barrier_head', {})
    num_classes = cfg.get('model', {}).get('num_classes', 3)

    model = StandaloneLSTM(
        num_features=num_features,
        hidden_dim=lstm_cfg.get('hidden_dim', 128),
        num_layers=lstm_cfg.get('num_layers', 2),
        lstm_dropout=lstm_cfg.get('dropout', 0.2),
        dir_hidden=dir_head_cfg.get('hidden_dim', 128),
        dir_dropout=dir_head_cfg.get('dropout', 0.3),
        bar_hidden=bar_head_cfg.get('hidden_dim', 64),
        bar_dropout=bar_head_cfg.get('dropout', 0.2),
        num_classes=num_classes,
    )
    return model
