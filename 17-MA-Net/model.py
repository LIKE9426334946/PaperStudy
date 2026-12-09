"""二维 MA-Net。直接运行本文件可演示一次分割前向并导出同一模型。"""

from pathlib import Path

import torch
from torch import Tensor, nn

if __package__:
    from .blocks import EncoderStage, MultiScaleFusionAttentionBlock, PositionWiseAttentionBlock
else:
    from blocks import EncoderStage, MultiScaleFusionAttentionBlock, PositionWiseAttentionBlock


class MANet(nn.Module):
    """每次预测一个分割任务。默认输入单通道 CT，输出一个前景 logit 图。"""

    def __init__(self, in_channels: int = 1, num_classes: int = 1) -> None:
        super().__init__()
        self.encoder1 = EncoderStage(in_channels, 32)
        self.encoder2 = EncoderStage(32, 64)
        self.encoder3 = EncoderStage(64, 128)
        self.encoder4 = EncoderStage(128, 256)
        self.pab = PositionWiseAttentionBlock()
        self.decoder4 = MultiScaleFusionAttentionBlock(512, 256)
        self.decoder3 = MultiScaleFusionAttentionBlock(256, 128)
        self.decoder2 = MultiScaleFusionAttentionBlock(128, 64)
        self.decoder1 = MultiScaleFusionAttentionBlock(64, 32)
        self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, image: Tensor) -> Tensor:
        # 示例输入 [B, 1, 256, 256]，skip 保留本级下采样之前的特征。
        skip1, x = self.encoder1(image)  # skip1 [B,  32, 256, 256]
        skip2, x = self.encoder2(x)      # skip2 [B,  64, 128, 128]
        skip3, x = self.encoder3(x)      # skip3 [B, 128,  64,  64]
        skip4, x = self.encoder4(x)      # skip4 [B, 256,  32,  32]，x [B, 256, 16, 16]
        x = self.pab(x)                 # [B, 512, 16, 16]

        x = self.decoder4(x, skip4)     # [B, 256,  32,  32]
        x = self.decoder3(x, skip3)     # [B, 128,  64,  64]
        x = self.decoder2(x, skip2)     # [B,  64, 128, 128]
        x = self.decoder1(x, skip1)     # [B,  32, 256, 256]
        return self.head(x)             # 原始 logits [B, num_classes, H, W]


if __name__ == "__main__":
    from importlib.util import find_spec

    import onnx

    torch.manual_seed(17)
    model = MANet().eval()
    image = torch.randn(1, 1, 256, 256)
    onnx_path = Path(__file__).with_name("ma_net.onnx")

    with torch.no_grad():
        logits = model(image)
        print(f"输入 {tuple(image.shape)} → 输出 logits {tuple(logits.shape)}")
        print("左上角 2×2 像素的 logits", logits[0, 0, :2, :2].tolist())

        # 同一个实例、同一组权重、同一个 image，导出直接调用上面的 MANet.forward。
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
    print(f"ONNX 结构检查通过，文件已保存到 {onnx_path}")
    if find_spec("onnxruntime") is not None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        (result,) = session.run(["logits"], {"image": image.numpy()})
        onnx_logits = torch.from_numpy(result)
        torch.testing.assert_close(onnx_logits, logits, rtol=1e-4, atol=2e-5)
        max_error = (onnx_logits - logits).abs().max().item()
        print(f"全部 {logits.numel()} 个 logits 通过数值对照，最大绝对误差 {max_error:.3e}")
