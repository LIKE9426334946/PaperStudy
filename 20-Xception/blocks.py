"""Xception 图 5 中的可分离卷积、下采样残差块和中间流残差块。"""

import torch.nn.functional as F
from torch import Tensor, nn


def batch_norm(channels: int) -> nn.BatchNorm2d:
    # Keras 默认保留 0.99 的历史统计量，PyTorch 的 momentum 表示新统计量的权重。
    return nn.BatchNorm2d(channels, eps=1e-3, momentum=0.01)


class SeparableConvBN(nn.Module):
    """逐通道 3×3 卷积 → 逐点 1×1 卷积 → BN。调用方决定 ReLU 的位置。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = batch_norm(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.depthwise(x)  # [B, Cin, H, W]，每个输入通道独立使用一个 3×3 核
        x = self.pointwise(x)  # [B, Cout, H, W]，在同一位置混合全部 Cin 个通道
        return self.bn(x)


class DownsampleBlock(nn.Module):
    """入口流的三个下采样块和出口流的第一个块，两个分支都以步幅 2 下采样。"""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        start_with_relu: bool = True,
    ) -> None:
        super().__init__()
        self.start = nn.ReLU() if start_with_relu else nn.Identity()
        self.sep1 = SeparableConvBN(in_channels, hidden_channels)
        self.sep2 = SeparableConvBN(hidden_channels, out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
            batch_norm(out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        shortcut = self.shortcut(x)  # 分支取自原始输入，投影到下采样后的尺寸与通道数
        x = self.sep1(self.start(x))
        x = self.sep2(F.relu(x))

        # Keras 的 3×3、步幅 2 SAME 池化。奇数边两端各填 1。
        # 偶数边从下标 0 开窗，ceil_mode 保留右侧或底部最后一个不完整的窗口。
        height, width = x.shape[-2:]
        x = F.max_pool2d(
            x, kernel_size=3, stride=2, padding=(height % 2, width % 2), ceil_mode=True,
        )
        return x + shortcut  # [B, Cout, ceil(H/2), ceil(W/2)]


class MiddleBlock(nn.Module):
    """中间流的恒等残差块，三次可分离卷积均保持通道数和分辨率。"""

    def __init__(self, channels: int = 728) -> None:
        super().__init__()
        self.sep1 = SeparableConvBN(channels, channels)
        self.sep2 = SeparableConvBN(channels, channels)
        self.sep3 = SeparableConvBN(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.sep1(F.relu(x))
        x = self.sep2(F.relu(x))
        x = self.sep3(F.relu(x))
        return x + shortcut  # 对 299×299 输入，两个分支均为 [B, 728, 19, 19]
