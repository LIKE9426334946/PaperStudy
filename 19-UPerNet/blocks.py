"""UPerNet 的 ResNet-50 编码器、金字塔池化、FPN 和任务头。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def conv_bn_relu(in_channels: int, out_channels: int, kernel: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


def resize_like(feature: Tensor, reference: Tensor) -> Tensor:
    # 直接取目标高宽，奇数尺寸也能与侧向特征逐位置相加。
    return F.interpolate(feature, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class Bottleneck(nn.Module):
    """1×1 降维、3×3 空间卷积、1×1 升维，最后做残差加法。"""

    def __init__(self, in_channels: int, width: int, stride: int = 1) -> None:
        super().__init__()
        out_channels = 4 * width
        self.reduce = conv_bn_relu(in_channels, width, 1)
        self.spatial = conv_bn_relu(width, width, 3, stride)
        self.expand = nn.Sequential(
            nn.Conv2d(width, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        residual = self.shortcut(x)
        x = self.reduce(x)
        x = self.spatial(x)
        x = self.expand(x)
        return F.relu(x + residual)


class ResNet50Encoder(nn.Module):
    """Res-2 至 Res-5 分别有 3、4、6、3 个 Bottleneck，输出步幅为 4、8、16、32。"""

    def __init__(self) -> None:
        super().__init__()
        # 作者实现使用三层 3×3 的 stem。只有第一层卷积和末尾的池化下采样。
        self.stem = nn.Sequential(
            conv_bn_relu(3, 64, 3, stride=2),
            conv_bn_relu(64, 64, 3),
            conv_bn_relu(64, 128, 3),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.res2 = self._stage(128, 64, blocks=3, stride=1)
        self.res3 = self._stage(256, 128, blocks=4, stride=2)
        self.res4 = self._stage(512, 256, blocks=6, stride=2)
        self.res5 = self._stage(1024, 512, blocks=3, stride=2)

    @staticmethod
    def _stage(in_channels: int, width: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [Bottleneck(in_channels, width, stride)]
        layers.extend(Bottleneck(4 * width, width) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def forward_c2(self, image: Tensor) -> Tensor:
        return self.res2(self.stem(image))

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        c2 = self.forward_c2(image)  # [B,  256, H/4,  W/4 ]
        c3 = self.res3(c2)           # [B,  512, H/8,  W/8 ]
        c4 = self.res4(c3)           # [B, 1024, H/16, W/16]
        c5 = self.res5(c4)           # [B, 2048, H/32, W/32]，各级高宽向上取整
        return c2, c3, c4, c5


def _bin_weights(length: int, bins: int, feature: Tensor) -> Tensor:
    """[bins, length]。每行是一个连续池化区间对各采样点的平均权重。"""
    centers = torch.arange(length, device=feature.device, dtype=feature.dtype)
    bin_width = length / bins
    edges = torch.arange(bins + 1, device=feature.device, dtype=feature.dtype) * bin_width
    offset = edges[:, None] - centers[None, :]

    # 线性插值基函数 max(1-|t|, 0) 从负无穷到 offset 的积分。
    left = (offset + 1).clamp(0, 1)
    right = (1 - offset).clamp(0, 1)
    integral = (left.square() + 1 - right.square()) * 0.5
    return (integral[1:] - integral[:-1]) / bin_width


def precise_grid_pool(x: Tensor, bins: int) -> Tensor:
    """全图 PrRoI Pooling。区域为 [0,W] × [0,H]，边界外采样值为 0。"""
    height_weights = _bin_weights(x.shape[-2], bins, x)
    width_weights = _bin_weights(x.shape[-1], bins, x)
    # 两个方向的插值权重可分离：[s,H] @ [B,C,H,W] @ [W,s] -> [B,C,s,s]。
    return (height_weights @ x) @ width_weights.T


class PyramidPooling(nn.Module):
    """在 C5 上提取四种网格尺度的上下文，拼上原始 C5 得到 P5。"""

    def __init__(self, in_channels: int, channels: int) -> None:
        super().__init__()
        self.bins = (1, 2, 3, 6)
        self.projections = nn.ModuleList(conv_bn_relu(in_channels, channels, 1) for _ in self.bins)
        self.bottleneck = conv_bn_relu(in_channels + len(self.bins) * channels, channels, 3)

    def forward(self, c5: Tensor) -> Tensor:
        branches = [c5]
        for bins, project in zip(self.bins, self.projections):
            pooled = precise_grid_pool(c5, bins)  # [B,2048,s,s]
            branches.append(project(resize_like(pooled, c5)))
        return self.bottleneck(torch.cat(branches, dim=1))


class FeaturePyramid(nn.Module):
    """自顶向下传递相加后的 M 层，每一级另用 3×3 卷积读出 P 层。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.lateral2 = conv_bn_relu(256, channels, 1)
        self.lateral3 = conv_bn_relu(512, channels, 1)
        self.lateral4 = conv_bn_relu(1024, channels, 1)
        self.smooth2 = conv_bn_relu(channels, channels, 3)
        self.smooth3 = conv_bn_relu(channels, channels, 3)
        self.smooth4 = conv_bn_relu(channels, channels, 3)

    def forward(
        self, c2: Tensor, c3: Tensor, c4: Tensor, p5: Tensor, *, all_levels: bool = True
    ) -> tuple[Tensor, ...]:
        m4 = self.lateral4(c4) + resize_like(p5, c4)
        m3 = self.lateral3(c3) + resize_like(m4, c3)
        m2 = self.lateral2(c2) + resize_like(m3, c2)
        p2 = self.smooth2(m2)
        if all_levels:
            return p2, self.smooth3(m3), self.smooth4(m4), p5
        return (p2,)  # 材质头只用 P2，其他输出卷积及其 BN 也可以跳过。


class SceneHead(nn.Module):
    def __init__(self, channels: int, classes: int) -> None:
        super().__init__()
        self.features = conv_bn_relu(channels, channels, 3)
        self.classifier = nn.Linear(channels, classes)

    def forward(self, p5: Tensor) -> Tensor:
        scene_vector = self.features(p5).mean(dim=(-2, -1))  # 全局平均池化 [B,D]
        return self.classifier(scene_vector)


class DenseHead(nn.Sequential):
    """物体、部件、材质使用同样的计算，各自拥有独立参数。"""

    def __init__(self, channels: int, classes: int) -> None:
        super().__init__(conv_bn_relu(channels, channels, 3), nn.Conv2d(channels, classes, 1))


class TextureHead(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(256, 128, 3),
            *(conv_bn_relu(128, 128, 3) for _ in range(3)),
        )
        self.classifier = nn.Conv2d(128, classes, 1)

    def forward(self, c2: Tensor) -> Tensor:
        # 图 4 的 no grad。纹理损失只更新上面的四层卷积及分类器。
        return self.classifier(self.features(c2.detach()))
