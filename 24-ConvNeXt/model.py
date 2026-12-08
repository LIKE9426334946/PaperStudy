"""A ConvNet for the 2020s (CVPR 2022)。运行本文件可演示并导出 ConvNeXt-T。"""

from pathlib import Path

import torch
from torch import Tensor, nn

if __package__:
    from .blocks import NORM_EPS, ConvNeXtBlock, LayerNorm2d
else:
    from blocks import NORM_EPS, ConvNeXtBlock, LayerNorm2d


# 论文第 3 节。每行依次是四个阶段的块数和输出通道数。
VARIANTS = {
    "tiny":   ((3, 3, 9, 3),  (96, 192, 384, 768)),
    "small":  ((3, 3, 27, 3), (96, 192, 384, 768)),
    "base":   ((3, 3, 27, 3), (128, 256, 512, 1024)),
    "large":  ((3, 3, 27, 3), (192, 384, 768, 1536)),
    "xlarge": ((3, 3, 27, 3), (256, 512, 1024, 2048)),
}


class ConvNeXt(nn.Module):
    """四阶段分类器。forward_stages 可单独查看每个阶段的特征图。"""

    def __init__(
        self, variant: str = "tiny", num_classes: int = 1000, drop_path_rate: float = 0.0
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"未知变体 {variant!r}，可选 {', '.join(VARIANTS)}")
        if num_classes < 1 or not 0.0 <= drop_path_rate < 1.0:
            raise ValueError("类别数须为正数，drop_path_rate 须在 [0, 1) 内")
        depths, widths = VARIANTS[variant]

        # 每个阶段都有独立入口。第一段先卷积再 LN，其余三段先 LN 再卷积。
        stem = nn.Sequential(
            nn.Conv2d(3, widths[0], kernel_size=4, stride=4),
            LayerNorm2d(widths[0]),
        )
        self.downsample_layers = nn.ModuleList([stem])
        for in_channels, out_channels in zip(widths, widths[1:]):
            downsample = nn.Sequential(
                LayerNorm2d(in_channels),
                nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample)

        self.stages = nn.ModuleList()
        total_blocks = sum(depths)
        block_index = 0
        for depth, width in zip(depths, widths):
            blocks = []
            for _ in range(depth):
                # 按整网块序号从 0 线性递增到设定的最大丢弃概率。
                probability = drop_path_rate * block_index / (total_blocks - 1)
                blocks.append(ConvNeXtBlock(width, probability))
                block_index += 1
            self.stages.append(nn.Sequential(*blocks))

        self.norm = nn.LayerNorm(widths[-1], eps=NORM_EPS)
        self.head = nn.Linear(widths[-1], num_classes)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                # 按 CVPR 补充材料表 5 取 0.2。作者发布代码中的 std 为 0.02。
                nn.init.trunc_normal_(layer.weight, std=0.2)
                nn.init.zeros_(layer.bias)

    def forward_stages(self, image: Tensor) -> list[Tensor]:
        x = image                       # [B, 3, H, W]
        features = []
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = downsample(x)           # Tiny 的四次入口分别输出 96、192、384、768 个通道
            x = stage(x)                # 同一阶段内保持 C、H、W
            features.append(x)          # 224×224 输入的边长依次为 56、28、14、7
        return features

    def forward(self, image: Tensor) -> Tensor:
        x = self.forward_stages(image)[-1]  # Tiny 的 224×224 输入得到 [B, 768, 7, 7]
        x = x.mean(dim=(2, 3))              # [B, 768]，全局平均池化
        x = self.norm(x)
        return self.head(x)                 # [B, num_classes]，原始 logits


if __name__ == "__main__":
    from importlib.util import find_spec

    import onnx

    torch.manual_seed(24)
    variant = "tiny"
    model = ConvNeXt(variant, drop_path_rate=0.1).eval()
    image = torch.randn(1, 3, 224, 224)
    onnx_path = Path(__file__).with_name(f"convnext_{variant}.onnx")

    with torch.no_grad():
        logits = model(image)
        print(f"输入 {tuple(image.shape)} → logits {tuple(logits.shape)}")
        print("第 1 张图的前 5 个 logits", logits[0, :5].tolist())

        # 复用上面的模型实例、权重和输入张量，导出器同样执行 ConvNeXt.forward。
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
        (result,) = session.run(["logits"], {"image": image.numpy()})
        onnx_logits = torch.from_numpy(result)
        torch.testing.assert_close(onnx_logits, logits, rtol=1e-4, atol=2e-5)
        max_error = (onnx_logits - logits).abs().max().item()
        print(f"{logits.numel()} 个 logits 全部通过数值校验，最大绝对误差 {max_error:.3e}")
