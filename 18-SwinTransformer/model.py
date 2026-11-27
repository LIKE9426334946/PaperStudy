"""Swin Transformer 图像分类模型。直接运行可演示 Swin-T、导出 ONNX 并核对 logits。"""

from pathlib import Path

import torch
from torch import Tensor, nn

if __package__:
    from .blocks import PatchEmbedding, PatchMerging, SwinTransformerBlock
else:
    from blocks import PatchEmbedding, PatchMerging, SwinTransformerBlock


# 下表给出论文 §3.3 的首阶段通道数和四个阶段的块数，每个注意力头均为 32 维。
VARIANTS = {
    "T": (96, (2, 2, 6, 2)),
    "S": (96, (2, 2, 18, 2)),
    "B": (128, (2, 2, 18, 2)),
    "L": (192, (2, 2, 18, 2)),
}


class SwinTransformer(nn.Module):
    """输入 [B, in_channels, H, W]，返回图像级 logits [B, num_classes]。"""

    def __init__(
        self,
        variant: str = "T",
        *,
        image_size: tuple[int, int] = (224, 224),
        in_channels: int = 3,
        num_classes: int = 1000,
        window_size: int = 7,
        drop_path_rate: float = 0.2,
        norm_before_reduction: bool = False,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant 应为 {tuple(VARIANTS)} 中的一个")
        if len(image_size) != 2 or min(*image_size, in_channels, num_classes, window_size) < 1:
            raise ValueError("图像高宽、通道数、类别数和窗口边长均须为正整数")
        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate 必须位于 [0, 1)")

        embed_dim, depths = VARIANTS[variant]
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, image_size)
        self.stages = nn.ModuleList()
        resolution = tuple((side + 3) // 4 for side in image_size)
        total_blocks = sum(depths)
        block_index = 0

        for stage_index, depth in enumerate(depths):
            dim = embed_dim * 2 ** stage_index
            layers = []
            if stage_index > 0:
                layers.append(PatchMerging(dim // 2, resolution, norm_before_reduction))
                resolution = tuple((side + 1) // 2 for side in resolution)
            for local_index in range(depth):
                shift = 0 if local_index % 2 == 0 else window_size // 2
                probability = drop_path_rate * block_index / (total_blocks - 1)
                block = SwinTransformerBlock(
                    dim=dim,
                    resolution=resolution,
                    num_heads=dim // 32,
                    window_size=window_size,
                    shift_size=shift,
                    drop_path=probability,
                )
                layers.append(block)
                block_index += 1
            self.stages.append(nn.Sequential(*layers))

        self.norm = nn.LayerNorm(8 * embed_dim)
        self.head = nn.Linear(8 * embed_dim, num_classes)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward_stages(self, image: Tensor) -> tuple[Tensor, ...]:
        """按顺序返回四个 [B, H_i, W_i, C_i] 特征图，可单独用于观察骨干。"""
        x = self.patch_embed(image)  # Swin-T: [B, 3, 224, 224] → [B, 56, 56, 96]
        features = []
        for stage in self.stages:
            x = stage(x)  # 第 2、3、4 阶段先合并图块，再交替执行窗口注意力块
            features.append(x)
        return tuple(features)

    def forward(self, image: Tensor) -> Tensor:
        last = self.forward_stages(image)[-1]  # Swin-T: [B, 7, 7, 768]
        pooled = self.norm(last).mean(dim=(1, 2))  # 对 49 个 token 做全局平均
        return self.head(pooled)                   # [B, 1000] 未归一化的分类分数


if __name__ == "__main__":
    import onnx
    import onnxruntime as ort

    torch.manual_seed(18)
    model = SwinTransformer(variant="T").eval()
    image = torch.randn(1, 3, 224, 224)
    onnx_path = Path("swin_t.onnx")

    with torch.no_grad():
        logits = model(image)
        print(f"输入 {tuple(image.shape)} → 分类 logits {tuple(logits.shape)}")
        print("前 5 个 logits", logits[0, :5].tolist())

        # 将刚才执行过的实例和输入直接传给导出器，入口仍为 SwinTransformer.forward。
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
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    result = session.run(["logits"], {"image": image.numpy()})[0]
    onnx_logits = torch.from_numpy(result)
    torch.testing.assert_close(onnx_logits, logits, rtol=1e-4, atol=1e-5)
    max_error = (onnx_logits - logits).abs().max().item()
    print(f"ONNX 结构检查与全部 logits 的数值核对通过，最大绝对误差 {max_error:.3e}")
    print(f"导出位置 {onnx_path.resolve()}")
