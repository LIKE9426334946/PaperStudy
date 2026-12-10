"""论文第 6 页式 (1)–(6)。只用于评估，不参与模型前向和 ONNX 导出。"""

import torch
from torch import Tensor
from torch.nn import functional as F


def confusion_matrix(pred: Tensor, target: Tensor, num_classes: int,
                     ignore_index: int | None = None) -> Tensor:
    """输入同形状的类别索引图。返回 [K, K] 计数，行是真值，列是预测。"""
    if pred.shape != target.shape:
        raise ValueError("pred 和 target 的形状必须相同")
    if ignore_index is not None:
        keep = target != ignore_index
        pred, target = pred[keep], target[keep]
    pred, target = pred.long().flatten(), target.long().flatten()
    if ((pred < 0) | (pred >= num_classes) | (target < 0) | (target >= num_classes)).any():
        raise ValueError("非忽略像素的类别编号必须在 [0, num_classes) 内")
    pairs = target * num_classes + pred
    return torch.bincount(pairs, minlength=num_classes**2).reshape(num_classes, num_classes)


def region_metrics(matrix: Tensor) -> dict[str, Tensor]:
    """按整个数据集累加后的混淆矩阵计算。分母为零的类别按 0 计入宏平均。"""
    counts = matrix.double()
    tp = counts.diag()
    fp = counts.sum(dim=0) - tp
    fn = counts.sum(dim=1) - tp
    tn = counts.sum() - tp - fp - fn

    # 式 (1) 按原排版会重复统计像素，另给出标准多分类 OA 供对照。
    oa_eq1 = tp.sum() / (tp + fp + tn + fn).sum().clamp_min(1)
    oa = tp.sum() / counts.sum().clamp_min(1)
    miou = (tp / (tp + fp + fn).clamp_min(1)).mean()         # 式 (2)
    precision = (tp / (tp + fp).clamp_min(1)).mean()          # 式 (3)
    recall = (tp / (tp + fn).clamp_min(1)).mean()             # 式 (4)
    f1_eq5 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    mean_f1 = (2 * tp / (2 * tp + fp + fn).clamp_min(1)).mean()
    return {
        "OA": oa, "OA_eq1": oa_eq1, "mIoU": miou,
        "precision": precision, "recall": recall,
        "F1_eq5": f1_eq5, "mean_F1": mean_f1,
    }


def inner_band(mask: Tensor, width: int) -> Tensor:
    """二值掩码减去腐蚀结果，得到向内 width 像素的边界带。图像外按背景处理。"""
    if width < 1 or mask.ndim != 3:
        raise ValueError("需要 [B, H, W] 二值掩码和正整数 width")
    mask = mask.bool()
    # 膨胀背景等价于求前景腐蚀的补集。方形窗口是离散化选择。
    background = F.pad((~mask).float().unsqueeze(1), (width,) * 4, value=1.0)
    near_background = F.max_pool2d(background, 2 * width + 1, stride=1)
    return mask & near_background.squeeze(1).bool()


def boundary_iou(pred: Tensor, target: Tensor, width: int = 1) -> Tensor:
    """式 (6)。输入某一类的 [B, H, W] 二值图，批内累加交并集，两者皆空时返回 1。"""
    if pred.shape != target.shape:
        raise ValueError("pred 和 target 的形状必须相同")
    p = inner_band(pred, width)          # P_d ∩ P
    g = inner_band(target, width)        # G_d ∩ G
    intersection = (p & g).sum().double()
    union = (p | g).sum()
    return torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
