"""图 1 的 ResNet-50 编码器。按正文使用 [3, 4, 6, 3]，不含分类层。"""

from torch import Tensor, nn
from torch.nn import functional as F


class Bottleneck(nn.Module):
    """ResNet 瓶颈残差块。下采样步长放在 3×3 卷积上（v1.5 习惯）。"""

    def __init__(self, in_channels: int, width: int, stride: int = 1):
        super().__init__()
        out_channels = 4 * width
        self.reduce = nn.Conv2d(in_channels, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.spatial = nn.Conv2d(width, width, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.expand = nn.Conv2d(width, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        identity = self.shortcut(x)                  # 对齐主分支的空间尺寸和通道
        y = F.relu(self.bn1(self.reduce(x)))         # 1×1 降维
        y = F.relu(self.bn2(self.spatial(y)))        # 3×3 空间特征
        y = self.bn3(self.expand(y))                 # 1×1 恢复到 4 × width
        return F.relu(y + identity)


def make_stage(in_channels: int, width: int, count: int, stride: int) -> nn.Sequential:
    # 只有首块可能改变形状，其余块均使用恒等捷径。
    layers = [Bottleneck(in_channels, width, stride)]
    layers.extend(Bottleneck(4 * width, width) for _ in range(count - 1))
    return nn.Sequential(*layers)


class ResNet50Encoder(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stage1 = make_stage(64, 64, count=3, stride=1)
        self.stage2 = make_stage(256, 128, count=4, stride=2)
        self.stage3 = make_stage(512, 256, count=6, stride=2)
        self.stage4 = make_stage(1024, 512, count=3, stride=2)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # 下列形状以 H、W 为 32 的倍数为例。
        x = self.stem(x)        # [B,   64, H/4,  W/4]
        c1 = self.stage1(x)     # [B,  256, H/4,  W/4]
        c2 = self.stage2(c1)    # [B,  512, H/8,  W/8]
        c3 = self.stage3(c2)    # [B, 1024, H/16, W/16]
        c4 = self.stage4(c3)    # [B, 2048, H/32, W/32]
        return c1, c2, c3, c4
