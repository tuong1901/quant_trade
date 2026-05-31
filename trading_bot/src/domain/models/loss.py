import torch
import torch.nn as nn
import torch.nn.functional as F

class TradingObjectiveLoss(nn.Module):
    """
    Hàm mất mát thiết kế riêng cho Trading (Focal Loss + False Negative Penalty)
    Giải quyết bài toán mất cân bằng lớp và hành vi "Tê liệt" (không trade).
    """
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0, penalty_weight: float = 2.0):
        """
        Args:
            alpha (Tensor): Trọng số của từng lớp để xử lý mất cân bằng [num_classes].
            gamma (float): Tham số của Focal Loss, làm giảm trọng số của mẫu dễ.
            penalty_weight (float): Mức phạt bổ sung khi bỏ lỡ tín hiệu trade (False Negative).
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.penalty_weight = penalty_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits (Tensor): Dự đoán chưa qua softmax, shape [B, num_classes]
            targets (Tensor): Nhãn thực tế, shape [B]
        """
        # Bước 1: Tính Cross Entropy cơ bản (không reduction)
        ce_loss = F.cross_entropy(logits, targets, reduction='none', weight=self.alpha)
        
        # Bước 2: Lấy xác suất dự đoán của nhãn đúng (pt)
        probs = torch.softmax(logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Bước 3: Tính Focal Loss
        # focal_term = (1 - pt)^gamma
        focal_term = (1 - pt) ** self.gamma
        focal_loss = focal_term * ce_loss
        
        # Bước 4: Thêm Penalty cho hành vi "Tê liệt" (Không trade)
        # Nếu target là 1 (Đáy) hoặc 2 (Đỉnh) nhưng model lại đoán 0 với xác suất cao -> Phạt
        prob_0 = probs[:, 0]
        
        # penalty chỉ áp dụng khi nhãn thực tế > 0 (là 1 hoặc 2)
        is_signal = (targets > 0).float()
        
        # Phạt tỷ lệ thuận với xác suất dự đoán sai vào nhãn 0
        fn_penalty = is_signal * prob_0 * self.penalty_weight
        
        # Tổng kết loss
        total_loss = focal_loss + fn_penalty
        
        return total_loss.mean()
