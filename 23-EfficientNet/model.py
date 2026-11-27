"""EfficientNet B0–B7。直接运行本文件可演示 B0 并导出同一条前向路径。"""

import math
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn

if __package__:
    from .blocks import ConvBNAct, MBConv
else:
    from blocks import ConvBNAct, MBConv


class Scale(NamedTuple):
    width: float
    depth: float
    resolution: int
    dropout: float

    @classmethod
    def from_phi(cls, phi: float, *, dropout: float) -> "Scale":
        """论文式 (3) 的连续缩放实验，输入边长取最近的整数像素。"""
        return cls(
            width=1.1 ** phi,
            depth=1.2 ** phi,
            resolution=round(224 * 1.15 ** phi),
            dropout=dropout,
        )


# 作者公布的离散配置，依次为宽度倍率、深度倍率、输入边长和分类头 dropout。
VARIANTS = {
    "b0": Scale(1.0, 1.0, 224, 0.2),
    "b1": Scale(1.0, 1.1, 240, 0.2),
    "b2": Scale(1.1, 1.2, 260, 0.3),
    "b3": Scale(1.2, 1.4, 300, 0.3),
    "b4": Scale(1.4, 1.8, 380, 0.4),
    "b5": Scale(1.6, 2.2, 456, 0.4),
    "b6": Scale(1.8, 2.6, 528, 0.5),
    "b7": Scale(2.0, 3.1, 600, 0.5),
}


class StageSpec(NamedTuple):
    expand_ratio: int
    kernel_size: int
    stride: int
    out_channels: int
    repeats: int


# 表 1 中的阶段 2–8。stride 只用于该阶段的第一个块。
B0_STAGES = (
    StageSpec(1, 3, 1, 16, 1),
    StageSpec(6, 3, 2, 24, 2),
    StageSpec(6, 5, 2, 40, 2),
    StageSpec(6, 3, 2, 80, 3),
    StageSpec(6, 5, 1, 112, 3),
    StageSpec(6, 5, 2, 192, 4),
    StageSpec(6, 3, 1, 320, 1),
)


def round_channels(channels: int, width: float) -> int:
    """按 8 对齐通道数。向下取整若损失超过 10%，则再增加 8 个通道。"""
    target = channels * width
    rounded = max(8, int(target + 4) // 8 * 8)
    if rounded < 0.9 * target:
        rounded += 8
    return rounded


class EfficientNet(nn.Module):
    """按给定的缩放配置构造分类器，输出每张图像的类别 logits。"""

    def __init__(
        self, scale: Scale = VARIANTS["b0"], num_classes: int = 1000,
        drop_connect_rate: float = 0.3,
    ) -> None:
        super().__init__()
        if min(scale.width, scale.depth, scale.resolution, num_classes) <= 0:
            raise ValueError("宽度、深度、分辨率和类别数必须为正数")
        if not (0 <= drop_connect_rate < 1 and 0 <= scale.dropout < 1):
            raise ValueError("drop_connect_rate 和 dropout 必须在 [0, 1) 内")
        self.image_size = scale.resolution
        channels = round_channels(32, scale.width)
        self.stem = ConvBNAct(3, channels, 3, stride=2)

        repeats = [math.ceil(stage.repeats * scale.depth) for stage in B0_STAGES]
        total_blocks = sum(repeats)
        block_index = 0
        self.stages = nn.ModuleList()
        for stage, count in zip(B0_STAGES, repeats):
            out_channels = round_channels(stage.out_channels, scale.width)
            blocks = []
            for index_in_stage in range(count):
                stride = stage.stride if index_in_stage == 0 else 1
                blocks.append(MBConv(
                    in_channels=channels,
                    out_channels=out_channels,
                    expand_ratio=stage.expand_ratio,
                    kernel_size=stage.kernel_size,
                    stride=stride,
                    drop_rate=drop_connect_rate * block_index / total_blocks,
                ))
                channels = out_channels
                block_index += 1
            self.stages.append(nn.Sequential(*blocks))

        head_channels = round_channels(1280, scale.width)
        self.head = ConvBNAct(channels, head_channels, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(scale.dropout)
        self.classifier = nn.Linear(head_channels, num_classes)

        # 作者实现按 fan_out 初始化。逐通道卷积中每个输入通道只连一个输出。
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                fan_out = math.prod(layer.kernel_size) * layer.out_channels // layer.groups
                nn.init.normal_(layer.weight, std=math.sqrt(2.0 / fan_out))
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        bound = 1.0 / math.sqrt(num_classes)
        nn.init.uniform_(self.classifier.weight, -bound, bound)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, image: Tensor) -> Tensor:
        # 以下形状以 B0、224×224 RGB 图像为例。
        x = self.stem(image)               # [B, 32, 112, 112]
        for stage in self.stages:          # 输出通道 16 → 24 → 40 → 80 → 112 → 192 → 320
            x = stage(x)
        x = self.head(x)                   # [B, 320, 7, 7] → [B, 1280, 7, 7]
        x = self.pool(x).flatten(1)        # [B, 1280]
        x = self.dropout(x)
        return self.classifier(x)          # [B, num_classes]


if __name__ == "__main__":
    from importlib.util import find_spec

    import onnx

    torch.manual_seed(23)
    variant = "b0"
    model = EfficientNet(VARIANTS[variant]).eval()
    image = torch.randn(1, 3, model.image_size, model.image_size)
    onnx_path = Path(__file__).with_name(f"efficientnet_{variant}.onnx")

    with torch.no_grad():
        logits = model(image)
        print(f"输入 {tuple(image.shape)} → logits {tuple(logits.shape)}")
        print("第 1 张图的前 5 个 logits", logits[0, :5].tolist())

        # 直接复用刚才的 model 和 image，两次都调用 EfficientNet.forward。
        torch.onnx.export(
            model,
            (image,),
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
            opset_version=18,
            dynamo=True,
            optimize=False,
            external_data=False,
        )

    onnx.checker.check_model(str(onnx_path))
    print(f"ONNX 结构检查通过，已保存到 {onnx_path}")
    if find_spec("onnxruntime") is not None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        (ort_output,) = session.run(["logits"], {"image": image.numpy()})
        ort_logits = torch.from_numpy(ort_output)
        torch.testing.assert_close(ort_logits, logits, rtol=1e-4, atol=1e-7)
        print(f"全部 logits 对齐，最大绝对误差 {(ort_logits - logits).abs().max().item():.3e}")
    else:
        print("安装 onnxruntime 后再运行，可同时检查两端 logits 的数值一致性。")
