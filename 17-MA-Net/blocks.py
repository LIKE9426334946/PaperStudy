"""MA-Net 图 1–4 的编码、位置注意力和解码模块。张量布局均为 NCHW。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def conv_gn_relu(in_channels: int, out_channels: int, kernel_size: int) -> nn.Sequential:
    """图 2 中的一个卷积单元。论文未给出 GN 分组数，这里使用 8 组。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(),
    )


class ResBlock(nn.Module):
    """图 2：三个 3×3 单元与一个 1×1 投影分支相加，分辨率保持不变。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = conv_gn_relu(in_channels, out_channels, 3)
        self.conv2 = conv_gn_relu(out_channels, out_channels, 3)
        self.conv3 = conv_gn_relu(out_channels, out_channels, 3)
        self.shortcut = conv_gn_relu(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.shortcut(x)
        features = self.conv1(x)
        features = self.conv2(features)
        features = self.conv3(features)
        return features + residual  # 两个分支各自在相加前经过 GN 和 ReLU


class EncoderStage(nn.Module):
    """图 1：保存 Res-block 的输出作跳跃连接，再做步长为 2 的卷积。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.res_block = ResBlock(in_channels, out_channels)
        self.downsample = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        skip = self.res_block(x)
        return skip, self.downsample(skip)


class PositionWiseAttentionBlock(nn.Module):
    """图 3 的 PAB。在最低分辨率上为每个目标位置汇集全图的信息。"""

    def __init__(self) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(256, 512, 3, padding=1)
        self.proj_a = nn.Conv2d(512, 64, 1)
        self.proj_b = nn.Conv2d(512, 64, 1)
        self.proj_c = nn.Conv2d(512, 512, 1)
        self.alpha = nn.Parameter(torch.zeros(()))  # 式 (2) 中可学习的标量，初值为 0
        self.output_conv = nn.Conv2d(512, 512, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        base = self.input_conv(x)  # I' [B, 512, h, w]，N = h*w
        a = self.proj_a(base).flatten(2).transpose(1, 2)  # [B, N, 64]
        b = self.proj_b(base).flatten(2)                   # [B, 64, N]
        values = self.proj_c(base).flatten(2).transpose(1, 2)  # [B, N, 512]

        # 式 (1)：图 3 中 A @ B 得到 [来源 i, 目标 j]，每个 j 对所有 i 归一化。
        scores_ij = torch.bmm(a, b)
        attention_ji = scores_ij.transpose(1, 2).softmax(dim=-1)  # [B, N, N]
        context = torch.bmm(attention_ji, values)                 # [B, N, 512]
        context = context.transpose(1, 2).reshape_as(base)

        # 式 (2) 给出残差相加处的结果，图 3 在其后还有一个 3×3 卷积。
        return self.output_conv(base + self.alpha * context)


class ChannelGate(nn.Module):
    """图 4 的一条 SE 分支。输出可广播的通道权重 [B, C, 1, 1]。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels // 16  # 式 (7)、(8)，论文取 r=16
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, feature: Tensor) -> Tensor:
        pooled = feature.mean(dim=(2, 3))  # 式 (5)、(6)：[B, C, H, W] -> [B, C]
        hidden = F.relu(self.reduce(pooled))
        weights = torch.sigmoid(self.expand(hidden))
        return weights[:, :, None, None]


class MultiScaleFusionAttentionBlock(nn.Module):
    """图 4 的 MFAB。high 来自上一层解码特征，skip 来自同尺度编码层。"""

    def __init__(self, high_channels: int, skip_channels: int) -> None:
        super().__init__()
        # 式 (4) 的卷积只写出了各输入通道与卷积核乘积的和。
        self.project = nn.Conv2d(high_channels, skip_channels, 1, bias=False)
        self.refine = nn.Conv2d(skip_channels, skip_channels, 3, padding=1, bias=False)
        self.high_gate = ChannelGate(skip_channels)
        self.skip_gate = ChannelGate(skip_channels)
        self.fuse1 = nn.Conv2d(2 * skip_channels, skip_channels, 3, padding=1)
        self.fuse2 = nn.Conv2d(skip_channels, skip_channels, 3, padding=1)

    def forward(self, high: Tensor, skip: Tensor) -> Tensor:
        # 图 1 的上采样在进入图 4 之前。按 skip 的尺寸对齐，也适用于奇数边长。
        high = F.interpolate(high, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        high = self.refine(self.project(high))  # 式 (3)、(4)：两路现在均为 [B, C, H, W]

        weights = self.skip_gate(skip) + self.high_gate(high)  # 式 (9)：[B, C, 1, 1]
        weighted_high = high * weights                         # 式 (10)：只缩放高层特征
        merged = torch.cat((skip, weighted_high), dim=1)        # [B, 2C, H, W]
        return self.fuse2(self.fuse1(merged))                   # [B, C, H, W]
