"""MSBANet 的解码器模块。图中未给出的超参数及残差解释见 README。"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MultiScaleMHSA(nn.Module):
    """图 2 左。保留每个位置的查询，用多尺度上下文生成较短的 K、V。"""

    def __init__(self, channels: int, heads: int, pool_size: int,
                 dilations: tuple[int, int, int]):
        super().__init__()
        if heads < 1 or channels % heads != 0:
            raise ValueError("heads 必须为正且能整除 channels")
        self.heads = heads
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        hidden = max(1, channels // 4)

        # 左支路。把图中的 FC 和其后的两个 1×1 卷积分开实现。
        self.fc = nn.Linear(channels, channels)
        self.channel_down = nn.Conv2d(channels, hidden, 1)
        self.channel_up = nn.Conv2d(hidden, channels, 1)

        # 右支路。三路共用输入投影，不同 dilation 的 3×3 逐通道卷积
        # 各自接一个 1×1 逐点卷积，输出相加后再融合。
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden, hidden, 3, padding=d, dilation=d, groups=hidden),
                nn.Conv2d(hidden, channels, 1),
            )
            for d in dilations
        ])
        self.mix = nn.Conv2d(channels, channels, 1)
        self.pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))

        # 工程补全。用逐像素线性映射实现注意力内部的四个投影。
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)

    def split_heads(self, x: Tensor) -> Tensor:
        # [B, C, h, w] -> [B, heads, d, h*w] -> [B, heads, h*w, d]
        return x.reshape(x.shape[0], self.heads, self.head_dim, -1).transpose(-2, -1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        # 1. 全局描述符生成通道权重，广播回原空间。
        descriptor = F.adaptive_avg_pool2d(x, 1).flatten(1)   # [B, C]
        descriptor = self.fc(descriptor).reshape(b, c, 1, 1)
        weights = self.channel_up(F.relu6(self.channel_down(descriptor)))
        channel_feature = x * torch.sigmoid(weights)          # [B, C, h, w]

        # 2. 多尺度调制后再池化。图中此处为乘法，没有 sigmoid。
        reduced = self.reduce(x)
        branch1, branch2, branch3 = (branch(reduced) for branch in self.branches)
        modulation = self.mix(branch1 + branch2 + branch3)
        context = self.pool(x * modulation)                   # [B, C, S, S]

        # 3. N=h*w, M=S*S, d=C/heads。softmax 沿 M 个上下文位置归一化。
        q = self.split_heads(self.q_proj(x))                  # [B, heads, N, d]
        k = self.split_heads(self.k_proj(context))            # [B, heads, M, d]
        v = self.split_heads(self.v_proj(context))            # [B, heads, M, d]
        scores = (q @ k.transpose(-2, -1)) * self.scale       # [B, heads, N, M]
        attention = scores.softmax(dim=-1)
        attended = attention @ v                              # [B, heads, N, d]
        merged = attended.transpose(-2, -1).reshape(b, c, h, w)
        return self.out_proj(merged) + channel_feature


class MConvGLU(nn.Module):
    """图 2 右。两个 Linear 分支分别生成门控输入和内容。"""

    def __init__(self, channels: int):
        super().__init__()
        # Linear 在每个像素独立作用，参考实现取隐藏宽度等于 C。
        self.gate_proj = nn.Linear(channels, channels)
        self.value_proj = nn.Linear(channels, channels)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.dw7 = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.out_proj = nn.Linear(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        pixels = x.permute(0, 2, 3, 1)                       # [B, h, w, C]
        u = self.gate_proj(pixels).permute(0, 3, 1, 2)       # [B, C, h, w]
        value = self.value_proj(pixels)
        # 先相加，再激活并逐元素门控。图中没有写明激活函数，这里选 GELU。
        gate = F.gelu(self.dw3(u) + self.dw5(u) + self.dw7(u))
        gated = gate.permute(0, 2, 3, 1) * value
        delta = self.out_proj(gated).permute(0, 3, 1, 2)
        return x + delta                                     # 图 2 右侧内部残差


class MSTB(nn.Module):
    """图 2 中。MHSA 和 MConvGLU 各接 BN，保留图中的两条外部捷径。"""

    def __init__(self, channels: int, heads: int, pool_size: int,
                 dilations: tuple[int, int, int]):
        super().__init__()
        self.mhsa = MultiScaleMHSA(channels, heads, pool_size, dilations)
        self.bn1 = nn.BatchNorm2d(channels)
        self.glu = MConvGLU(channels)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        y = x + self.bn1(self.mhsa(x))
        return y + self.bn2(self.glu(y))                     # [B, C, h, w]


class GLFM(nn.Module):
    """图 3。上采样后，通道选择与空间引导分别作用于融合结果。"""

    def __init__(self, channels: int):
        super().__init__()
        self.channel_gate = nn.Conv2d(2 * channels, 2 * channels, 1)
        self.merge = nn.Conv2d(2 * channels, channels, 1)
        # 工程补全。空间分支每个位置给出一个标量，所有通道共享。
        self.deep_score = nn.Conv2d(channels, 1, 1)
        self.skip_score = nn.Conv2d(channels, 1, 1)

    def forward(self, deep: Tensor, skip: Tensor) -> Tensor:
        deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        joined = torch.cat((deep, skip), dim=1)               # [B, 2C, h, w]
        pooled = F.adaptive_avg_pool2d(joined, 1)
        channel = torch.sigmoid(self.channel_gate(pooled))    # [B, 2C, 1, 1]
        fused = self.merge(joined * channel)                  # [B, C, h, w]
        spatial = torch.sigmoid(self.deep_score(deep) + self.skip_score(skip))
        return fused * spatial                                # 广播 [B, 1, h, w]


class UBAM(nn.Module):
    """图 4。按显式公式使用 1 - H/log(K)，低熵处的残差增益更大。"""

    def __init__(self, num_classes: int):
        super().__init__()
        if num_classes < 2:
            raise ValueError("熵归一化需要至少两个类别，二分类请使用 num_classes=2")
        self.max_entropy = math.log(num_classes)

    def forward(self, features: Tensor, logits: Tensor) -> Tensor:
        # log_softmax 避免对下溢为零的概率直接取对数。
        log_p = F.log_softmax(logits, dim=1)                 # [B, K, h, w]
        entropy = -(log_p.exp() * log_p).sum(dim=1, keepdim=True)
        attention = (1.0 - entropy / self.max_entropy).clamp(0.0, 1.0)
        return features + features * attention               # [B, C, h, w]
