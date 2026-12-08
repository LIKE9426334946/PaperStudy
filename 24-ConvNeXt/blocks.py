"""ConvNeXt V1 的通道归一化、随机深度和残差块。"""

import torch
from torch import Tensor, nn


NORM_EPS = 1e-6


class LayerNorm2d(nn.Module):
    """对 NCHW 特征图的每个空间位置独立做通道 LayerNorm。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=NORM_EPS)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 3, 1)   # [B, H, W, C]，LayerNorm 归一化最后一维
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class DropPath(nn.Module):
    """训练时为每张图采样一个掩码，作用于整个残差分支。"""

    def __init__(self, probability: float) -> None:
        super().__init__()
        if not 0.0 <= probability < 1.0:
            raise ValueError("DropPath 的概率须在 [0, 1) 内")
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.probability == 0.0:
            return x
        keep = 1.0 - self.probability
        mask = x.new_empty((x.shape[0], 1, 1, 1)).bernoulli_(keep)
        return x * (mask / keep)


class ConvNeXtBlock(nn.Module):
    """图 4 的残差块。空间混合在 C 个通道上进行，逐点映射在块内扩展到 4C。"""

    def __init__(self, channels: int, drop_path: float = 0.0) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=7, padding=3, groups=channels
        )
        self.norm = nn.LayerNorm(channels, eps=NORM_EPS)
        self.expand = nn.Linear(channels, 4 * channels)
        self.act = nn.GELU()
        self.project = nn.Linear(4 * channels, channels)
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))  # Layer Scale，补充材料表 5
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.depthwise(x)           # [B, C, H, W]，每个通道各用一个 7×7 核
        x = x.permute(0, 2, 3, 1)       # [B, H, W, C]
        x = self.norm(x)
        x = self.expand(x)              # [B, H, W, 4C]，各位置共享同一组权重
        x = self.act(x)
        x = self.project(x)             # [B, H, W, C]
        x = x * self.gamma              # [C] 广播到批次和两个空间维度
        x = x.permute(0, 3, 1, 2)       # [B, C, H, W]，与 shortcut 对齐
        return shortcut + self.drop_path(x)
