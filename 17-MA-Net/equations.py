"""论文式 (11)–(14)。这些计算独立于模型前向和 ONNX 导出。"""

import torch
from torch import Tensor
from torch.nn import functional as F


def paper_loss(logits: Tensor, target: Tensor, alpha: float = 0.5, beta: float = 2.0) -> Tensor:
    """式 (11) 的前景项直译。两个输入同形，target 为 0/1。

    原式未指定空间归约。这里先逐像素代入印刷公式，再对像素和批次求平均。
    按这种读法，背景像素的贡献为零。该选择仅用于对照公式。
    """
    if logits.shape != target.shape:
        raise ValueError("logits 和 target 应具有相同形状，例如 [B, 1, H, W]")
    y = target.to(logits)
    p = logits.sigmoid()
    log_term = y * F.logsigmoid(logits)
    overlap_term = y * p / (y + p).clamp_min(torch.finfo(p.dtype).tiny)
    return -(alpha * log_term + beta * overlap_term).mean()


def binary_metrics(pred_mask: Tensor, target_mask: Tensor) -> dict[str, Tensor]:
    """式 (12)–(14)。输入布尔掩膜 [B, ...]，逐病例返回 Dice、VOE、RVD。

    分母为零时返回 NaN，便于在汇总前识别空病例。RVD 保留正负号。
    """
    if pred_mask.shape != target_mask.shape or pred_mask.ndim < 2:
        raise ValueError("两个掩膜均应为 [B, ...] 且形状相同")
    if pred_mask.dtype != torch.bool or target_mask.dtype != torch.bool:
        raise ValueError("请传入离散布尔掩膜，例如 logits >= 0 和 target.bool()")

    dims = tuple(range(1, pred_mask.ndim))
    pred_size = pred_mask.sum(dim=dims, dtype=torch.float64)
    target_size = target_mask.sum(dim=dims, dtype=torch.float64)
    intersection = (pred_mask & target_mask).sum(dim=dims, dtype=torch.float64)
    total = pred_size + target_size
    union = total - intersection
    return {
        "dice": 2 * intersection / total,
        "voe": 1 - intersection / union,
        "rvd": (pred_size - target_size) / target_size.masked_fill(target_size == 0, torch.nan),
    }
