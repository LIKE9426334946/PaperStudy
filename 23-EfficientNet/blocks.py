"""EfficientNet 的卷积、通道注意力和移动倒残差块。张量采用 [B, C, H, W]。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def same_padding(size: int, kernel: int, stride: int) -> tuple[int, int]:
    """TensorFlow SAME 将输出长度设为 ceil(size / stride)，多出的填充放在后侧。"""
    output_size = (size + stride - 1) // stride
    total = max((output_size - 1) * stride + kernel - size, 0)
    return total // 2, total - total // 2


class ConvBNAct(nn.Module):
    """卷积 → BatchNorm → Swish。线性投影通过 activate=False 跳过激活。"""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int,
        stride: int = 1, groups: int = 1, activate: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        # 网络只使用奇数卷积核。步幅为 1 时，SAME 等价于对称填充。
        padding = kernel_size // 2 if stride == 1 else 0
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, groups=groups, bias=False,
        )
        # TF 中旧均值的权重为 0.99，PyTorch 的 momentum 表示新统计量的权重。
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)
        self.act = nn.SiLU() if activate else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        if self.stride > 1:
            top, bottom = same_padding(x.shape[-2], self.kernel_size, self.stride)
            left, right = same_padding(x.shape[-1], self.kernel_size, self.stride)
            x = F.pad(x, (left, right, top, bottom))
        return self.act(self.bn(self.conv(x)))


class SqueezeExcitation(nn.Module):
    """为扩展特征的每个通道生成一个权重，在该通道的所有位置上共享。"""

    def __init__(self, expanded_channels: int, squeeze_channels: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(expanded_channels, squeeze_channels, kernel_size=1)
        self.expand = nn.Conv2d(squeeze_channels, expanded_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        descriptor = x.mean(dim=(2, 3), keepdim=True)         # [B, E, 1, 1]
        hidden = F.silu(self.reduce(descriptor))             # [B, S, 1, 1]
        weights = torch.sigmoid(self.expand(hidden))         # [B, E, 1, 1]
        return x * weights                                   # [B, E, H, W]


class MBConv(nn.Module):
    """移动倒残差块。深度卷积处理空间，两个逐点卷积混合通道。"""

    def __init__(
        self, in_channels: int, out_channels: int, expand_ratio: int,
        kernel_size: int, stride: int, drop_rate: float,
    ) -> None:
        super().__init__()
        expanded = in_channels * expand_ratio
        self.expand = (
            ConvBNAct(in_channels, expanded, 1) if expand_ratio != 1 else nn.Identity()
        )
        self.depthwise = ConvBNAct(
            expanded, expanded, kernel_size, stride=stride, groups=expanded,
        )
        self.se = SqueezeExcitation(expanded, max(1, in_channels // 4))
        self.project = ConvBNAct(expanded, out_channels, 1, activate=False)
        self.use_skip = stride == 1 and in_channels == out_channels
        self.drop_rate = drop_rate

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.expand(x)       # [B, C_in, H, W] → [B, E, H, W]
        x = self.depthwise(x)    # 各通道独立卷积 → [B, E, ceil(H/s), ceil(W/s)]
        x = self.se(x)           # 通道加权，形状相同
        x = self.project(x)      # 1×1 卷积与 BN → [B, C_out, ceil(H/s), ceil(W/s)]
        if self.use_skip:
            if self.training and self.drop_rate > 0:
                # 每张图独立决定是否保留整条残差分支。
                keep = 1.0 - self.drop_rate
                mask = x.new_empty((x.shape[0], 1, 1, 1)).bernoulli_(keep)
                x = x * mask / keep
            x = shortcut + x
        return x
