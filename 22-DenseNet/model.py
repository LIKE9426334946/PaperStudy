"""DenseNet 图像分类器。直接运行本文件可演示 DenseNet-121 并导出同一模型。"""

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .blocks import DenseBlock, Transition
else:
    from blocks import DenseBlock, Transition


# 表 1 中每个深度对应的增长率 k 和各块的 DenseLayer 个数。
IMAGENET_CONFIGS = {
    121: (32, (6, 12, 24, 16)),
    169: (32, (6, 12, 32, 32)),
    201: (32, (6, 12, 48, 32)),
    161: (48, (6, 12, 36, 24)),
}


class DenseNet(nn.Module):
    """入口卷积、交替排列的稠密块与过渡层、全局平均池化和线性分类器。"""

    def __init__(
        self,
        stem: nn.Module,
        stem_channels: int,
        block_layers: tuple[int, ...],
        growth_rate: int,
        num_classes: int,
        *,
        bottleneck: bool,
        compression: float,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0 < compression <= 1:
            raise ValueError("compression 必须在 (0, 1] 内")
        if num_classes < 1 or growth_rate < 1:
            raise ValueError("num_classes 和 growth_rate 必须为正数")
        self.stem = stem
        self.stages = nn.Sequential()
        channels = stem_channels
        for i, num_layers in enumerate(block_layers, start=1):
            block = DenseBlock(channels, num_layers, growth_rate, bottleneck, drop_rate)
            self.stages.add_module(f"block{i}", block)
            channels = block.out_channels
            if i < len(block_layers):
                out_channels = int(compression * channels)  # ⌊θC⌋
                if out_channels < 1:
                    raise ValueError("压缩后至少需要保留一个通道")
                transition = Transition(channels, out_channels, drop_rate)
                self.stages.add_module(f"transition{i}", transition)
                channels = out_channels

        self.final_norm = nn.BatchNorm2d(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

        # 论文采用 He 初始化。这里选 fan_in，BN 沿用 PyTorch 的 γ=1、β=0。
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.classifier.bias)

    def forward(self, image: Tensor) -> Tensor:
        # 以 ImageNet 的 DenseNet-121 为例。
        x = self.stem(image)  # [B, 3, 224, 224] → [B, 64, 56, 56]
        x = self.stages(x)  # block1 → transition1 → … → block4
        x = F.relu(self.final_norm(x))  # [B, 1024, 7, 7]
        x = self.pool(x)  # [B, 1024, 1, 1]
        x = torch.flatten(x, start_dim=1)  # [B, 1024]
        return self.classifier(x)  # logits [B, num_classes]


def densenet_imagenet(depth: int = 121, num_classes: int = 1000) -> DenseNet:
    """表 1 的四种 ImageNet DenseNet-BC，入口宽度 2k，过渡压缩率 0.5。"""
    if depth not in IMAGENET_CONFIGS:
        raise ValueError(f"ImageNet 深度可选 {tuple(IMAGENET_CONFIGS)}")
    growth_rate, block_layers = IMAGENET_CONFIGS[depth]
    channels = 2 * growth_rate
    stem = nn.Sequential(
        nn.Conv2d(3, channels, kernel_size=7, stride=2, padding=3, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    )
    return DenseNet(
        stem,
        channels,
        block_layers,
        growth_rate,
        num_classes,
        bottleneck=True,
        compression=0.5,
    )


def densenet_small(
    depth: int = 40,
    growth_rate: int = 12,
    num_classes: int = 10,
    *,
    bottleneck: bool = False,
    compression: float = 1.0,
    drop_rate: float = 0.0,
) -> DenseNet:
    """CIFAR / SVHN 的 32×32 模型，三个等长的块对应 32、16、8 三种分辨率。"""
    # 首卷积、两次过渡卷积和分类层占 4 层。每个 H_l 含 1 或 2 个卷积。
    divisor = 6 if bottleneck else 3
    layers_per_block, remainder = divmod(depth - 4, divisor)
    if remainder or layers_per_block < 1:
        raise ValueError(f"此配置要求 depth = {divisor}n + 4，其中 n 为正整数")

    channels = 2 * growth_rate if bottleneck and compression < 1 else 16
    stem = nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False)
    return DenseNet(
        stem,
        channels,
        (layers_per_block,) * 3,
        growth_rate,
        num_classes,
        bottleneck=bottleneck,
        compression=compression,
        drop_rate=drop_rate,
    )


if __name__ == "__main__":
    from importlib.util import find_spec

    import onnx

    torch.manual_seed(22)
    model = densenet_imagenet(depth=121).eval()
    image = torch.randn(1, 3, 224, 224)
    onnx_path = Path(__file__).with_name("densenet121.onnx")

    with torch.no_grad():
        logits = model(image)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"模型总共有参数：{ trainable_params/1e6:.2f}")
        print(f"输入 {tuple(image.shape)} → logits {tuple(logits.shape)}")
        print("第 1 张图的前 5 个 logits", logits[0, :5].tolist())

        # 直接传入上面的 model 和 image，导出的入口仍是 DenseNet.forward。
        torch.onnx.export(
            model,
            (image,),
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
            opset_version=18,
            dynamo=True,
            external_data=False,
        )

    onnx.checker.check_model(str(onnx_path))
    print(f"已导出并通过结构检查，文件位于 {onnx_path}")

    if find_spec("onnxruntime") is None:
        print("如需逐项比较 logits，可安装 onnxruntime 后重跑。")
    else:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        result = session.run(["logits"], {"image": image.numpy()})[0]
        onnx_logits = torch.from_numpy(result)
        torch.testing.assert_close(onnx_logits, logits, rtol=1e-4, atol=1e-5)
        max_error = (onnx_logits - logits).abs().max().item()
        print(f"全部 logits 通过数值核对，最大绝对误差 {max_error:.3e}")
