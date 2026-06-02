"""
=============================================================
MODULE: src/domain/models/loss.py
MỤC ĐÍCH: Hàm mất mát kết hợp cho kiến trúc Multi-Task Learning
=============================================================

CLASS MultiTaskTradingLoss:
    Kết hợp 2 thành phần loss:
    1. direction_loss → TradingObjectiveLoss (Focal Loss + False Negative Penalty)
       - Xử lý mất cân bằng nhãn (Hold >> Long/Short)
       - Phạt hành vi "tê liệt" (không chịu trade)
    2. barrier_loss   → nn.HuberLoss (cho alpha_up, alpha_down)
       - Ít nhạy với outlier hơn MSE
       - Penalize lỗi lớn nhưng ổn định với lỗi nhỏ
    total = w_dir * direction_loss + w_bar * barrier_loss

CLASS TradingObjectiveLoss:
    Giữ nguyên để tương thích ngược (dùng độc lập nếu không cần MTL).

LIÊN KẾT:
    - Model: src/domain/models/tcn_lstm.py → MultiTaskTCNLSTM.forward()
             trả về dict {'direction_logits': ..., 'barrier_pred': ...}
    - Config: config/model_config.yaml
              → loss_function.gamma, loss_function.penalty_weight
              → multi_task.direction_loss_weight, multi_task.barrier_loss_weight
    - Pipeline: src/application/train_pipeline.py → TrainPipeline._train_model()
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


# ------------------------------------------------------------------ #
#  THÀNH PHẦN 1: TRADING OBJECTIVE LOSS (Focal + False Negative Penalty)
# ------------------------------------------------------------------ #

class TradingObjectiveLoss(nn.Module):
    """
    Hàm mất mát thiết kế riêng cho Direction Head.

    Kết hợp:
        1. Focal Loss: giảm trọng số của mẫu dễ (Hold chiếm đa số)
           focal_loss = (1 - pt)^gamma * CE_loss
           → gamma cao → model tập trung nhiều hơn vào mẫu khó (Long/Short)

        2. False Negative Penalty: phạt thêm khi bot bỏ lỡ tín hiệu trade
           Nếu nhãn thực = 1/2 (Long/Short) nhưng model dự đoán 0 (Hold):
           fn_penalty = is_signal * P(Hold) * penalty_weight
           → Tăng penalty_weight nếu bot vẫn còn nhát (không chịu trade)

    Tham số:
        alpha          (Tensor [num_classes]): Trọng số lớp để xử lý mất cân bằng
        gamma          (float)               : Tham số Focal Loss (thường = 2.0)
        penalty_weight (float)               : Mức phạt False Negative (thường = 2.0)
    """

    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0,
                 penalty_weight: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.penalty_weight = penalty_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Tham số:
            logits  (Tensor [B, num_classes]): Dự đoán chưa qua softmax
            targets (Tensor [B])             : Nhãn thực tế (0, 1, hoặc 2)
        """
        # Bước 1: Cross Entropy cơ bản (có alpha weighting)
        ce_loss = F.cross_entropy(logits, targets, reduction='none', weight=self.alpha)

        # Bước 2: Tính xác suất của nhãn đúng (pt)
        probs = torch.softmax(logits, dim=-1)   # [B, num_classes]
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # [B]

        # Bước 3: Focal Loss = (1 - pt)^gamma * CE
        focal_term = (1 - pt) ** self.gamma
        focal_loss = focal_term * ce_loss       # [B]

        # Bước 4: False Negative Penalty
        # Nếu nhãn thực > 0 (Long/Short) nhưng model dự đoán là Hold → phạt thêm
        prob_hold = probs[:, 0]                         # P(Hold)
        is_trade_signal = (targets > 0).float()         # 1 nếu nhãn là Long/Short
        fn_penalty = is_trade_signal * prob_hold * self.penalty_weight  # [B]

        # Tổng hợp loss
        total_loss = focal_loss + fn_penalty
        return total_loss.mean()


# ------------------------------------------------------------------ #
#  THÀNH PHẦN 2: MULTI-TASK TRADING LOSS                              #
# ------------------------------------------------------------------ #

class MultiTaskTradingLoss(nn.Module):
    """
    Hàm mất mát tổng hợp cho kiến trúc Multi-Task Learning.

    Công thức:
        total_loss = w_dir * direction_loss + w_bar * barrier_loss

        direction_loss = TradingObjectiveLoss(direction_logits, y_direction)
            → Focal Loss (gamma=2) + False Negative Penalty

        barrier_loss = HuberLoss(barrier_pred, y_barrier)
            → Huber Loss: ít nhạy với outlier hơn MSE
            → delta=0.1: lỗi < 0.1 dùng MSE, lỗi > 0.1 dùng MAE
            (rào cản thường nằm trong khoảng 0.3% → 10% nên delta=0.05 phù hợp)

    Lý do chọn trọng số mặc định (w_dir=1.0, w_bar=0.5):
        - Direction accuracy quan trọng hơn (sai hướng → thua lỗ)
        - Barrier chỉ ảnh hưởng đến R/R ratio
        - Có thể điều chỉnh trong config: multi_task.direction_loss_weight

    Tham số:
        class_weights        (Tensor [num_classes]): Trọng số lớp từ TradingDataset
        gamma                (float): Tham số Focal Loss (mặc định 2.0)
        penalty_weight       (float): Mức phạt False Negative (mặc định 2.0)
        direction_loss_weight(float): Trọng số cho direction loss (mặc định 1.0)
        barrier_loss_weight  (float): Trọng số cho barrier loss (mặc định 0.5)
        huber_delta          (float): Ngưỡng delta của Huber Loss (mặc định 0.05)
    """

    def __init__(
        self,
        class_weights: torch.Tensor,
        gamma: float = 2.0,
        penalty_weight: float = 2.0,
        direction_loss_weight: float = 1.0,
        barrier_loss_weight: float = 0.5,
        huber_delta: float = 0.05,
    ):
        super().__init__()
        self.direction_loss_weight = direction_loss_weight
        self.barrier_loss_weight   = barrier_loss_weight

        # Direction Loss: Focal + False Negative Penalty
        self.direction_criterion = TradingObjectiveLoss(
            alpha=class_weights,
            gamma=gamma,
            penalty_weight=penalty_weight,
        )

        # Barrier Loss: Huber Loss
        # reduction='mean': lấy trung bình trên toàn batch và cả 2 output (alpha_up, alpha_down)
        self.barrier_criterion = nn.HuberLoss(reduction='mean', delta=huber_delta)

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        y_direction: torch.Tensor,
        y_barrier: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Tính tổng loss Multi-Task.

        Tham số:
            model_output (dict):
                'direction_logits' → Tensor [B, num_classes]  (chưa qua Softmax)
                'barrier_pred'     → Tensor [B, 2]            (alpha_up, alpha_down; đã qua Softplus)
            y_direction (Tensor [B]):
                Nhãn direction thực tế (LongTensor: 0=Hold, 1=Long, 2=Short)
            y_barrier (Tensor [B, 2]):
                Barrier targets thực tế (FloatTensor: [barrier_up, barrier_down])

        Trả về:
            dict:
                'total'     (Tensor): Loss tổng = w_dir * dir_loss + w_bar * bar_loss
                'direction' (Tensor): Direction loss (để theo dõi riêng)
                'barrier'   (Tensor): Barrier loss (để theo dõi riêng)
        """
        # ---- Direction Loss ----
        direction_logits = model_output['direction_logits']   # [B, num_classes]
        direction_loss = self.direction_criterion(direction_logits, y_direction)

        # ---- Barrier Loss ----
        barrier_pred = model_output['barrier_pred']           # [B, 2]
        # y_barrier có thể cần đảm bảo float32
        barrier_loss = self.barrier_criterion(
            barrier_pred, y_barrier.to(dtype=torch.float32)
        )

        # ---- Tổng hợp ----
        total_loss = (
            self.direction_loss_weight * direction_loss
            + self.barrier_loss_weight * barrier_loss
        )

        return {
            'total':     total_loss,
            'direction': direction_loss,
            'barrier':   barrier_loss,
        }

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        class_weights: torch.Tensor,
    ) -> 'MultiTaskTradingLoss':
        """
        Factory classmethod: khởi tạo từ dict config.

        Đọc từ config:
            loss_function.gamma              → gamma
            loss_function.penalty_weight     → penalty_weight
            multi_task.direction_loss_weight → direction_loss_weight
            multi_task.barrier_loss_weight   → barrier_loss_weight

        Tham số:
            cfg          (dict)  : Dict từ model_config.yaml
            class_weights(Tensor): Trọng số lớp từ TradingDataset.get_class_weights()
        """
        loss_cfg = cfg.get('loss_function', {})
        mtl_cfg  = cfg.get('multi_task', {})

        return cls(
            class_weights=class_weights,
            gamma=loss_cfg.get('gamma', 2.0),
            penalty_weight=loss_cfg.get('penalty_weight', 2.0),
            direction_loss_weight=mtl_cfg.get('direction_loss_weight', 1.0),
            barrier_loss_weight=mtl_cfg.get('barrier_loss_weight', 0.5),
            huber_delta=0.05,
        )
