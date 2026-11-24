"""DenseNet 第 3 节的三个模块。张量维度顺序为 [B, C, H, W]。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DenseLayer(nn.Module):
    """论文中的 H_l，输入块内已有的全部通道，输出 k 个新通道。"""

    def __init__(
        self, in_channels: int, growth_rate: int, bottleneck: bool, drop_rate: float
    ) -> None:
        super().__init__()
        # 基本版直接进入 3×3 路径。B 版先用 1×1 将宽度变为 4k。
        if bottleneck:
            hidden_channels = 4 * growth_rate
            self.bottleneck = nn.Sequential(
                nn.BatchNorm2d(in_channels),
                nn.ReLU(),
                nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
                nn.Dropout(drop_rate),
            )
        else:
            hidden_channels = in_channels
            self.bottleneck = nn.Identity()

        self.norm = nn.BatchNorm2d(hidden_channels)
        self.conv = nn.Conv2d(
            hidden_channels, growth_rate, kernel_size=3, padding=1, bias=False
        )
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x: Tensor) -> Tensor:
        x = self.bottleneck(x)       # B 版 [B, C, H, W] → [B, 4k, H, W]
        x = F.relu(self.norm(x))
        x = self.conv(x)             # [B, k, H, W]
        return self.dropout(x)       # 无数据增强的小图实验设 p=0.2


class DenseBlock(nn.Module):
    """同一分辨率下的稠密连接，每经过一个 DenseLayer 增加 k 个通道。"""

    def __init__(
        self,
        in_channels: int,
        num_layers: int,
        growth_rate: int,
        bottleneck: bool,
        drop_rate: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        channels = in_channels
        for _ in range(num_layers):
            self.layers.append(DenseLayer(channels, growth_rate, bottleneck, drop_rate))
            channels += growth_rate
        self.out_channels = channels  # C0 + num_layers × k

    def forward(self, x: Tensor) -> Tensor:
        features = [x]                      # 块的入口特征 x_0
        for layer in self.layers:
            new_features = layer(x)         # 式 (2)，x_l = H_l([x_0, ..., x_{l-1}])
            features.append(new_features)
            x = torch.cat(features, dim=1)  # [x_0, ..., x_l]，作为下一层的输入
        return x


class Transition(nn.Module):
    """块间过渡，先用 1×1 卷积混合通道，再用平均池化缩小空间尺寸。"""

    def __init__(self, in_channels: int, out_channels: int, drop_rate: float) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(drop_rate)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.norm(x))
        x = self.conv(x)        # [B, C, H, W] → [B, floor(θC), H, W]
        x = self.dropout(x)
        return self.pool(x)     # 偶数 H、W 时输出 [B, floor(θC), H/2, W/2]
