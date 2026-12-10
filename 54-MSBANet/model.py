"""MSBANet（图 1）。运行本文件可完成同一模型的前向演示、ONNX 导出与数值核对。"""

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .blocks import GLFM, MSTB, UBAM
    from .encoder import ResNet50Encoder
else:
    from blocks import GLFM, MSTB, UBAM
    from encoder import ResNet50Encoder


class SegmentationHead(nn.Module):
    """图 4 给出 UBAM 的两个输入，未规定分类器细节。这里用两个独立卷积。"""

    def __init__(self, channels: int, num_classes: int):
        super().__init__()
        self.ubam = UBAM(num_classes)
        self.coarse = nn.Conv2d(channels, num_classes, 1)
        self.refine = nn.Conv2d(channels, num_classes, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        logits = self.coarse(x)  # [B, K, H/4, W/4]，仅用于计算熵
        features = self.ubam(x, logits)  # [B, C, H/4, W/4]
        return self.refine(features)  # 邻域特征参与最终分类


class MSBANet(nn.Module):
    """输入 [B, 3, H, W]，返回未做 softmax 的 [B, K, H, W]。"""

    def __init__(self, num_classes: int = 6, channels: int = 512, heads: int = 16, pool_size: int = 8):
        super().__init__()
        self.encoder = ResNet50Encoder()
        self.proj1 = nn.Conv2d(256, channels, 1)
        self.proj2 = nn.Conv2d(512, channels, 1)
        self.proj3 = nn.Conv2d(1024, channels, 1)
        self.proj4 = nn.Conv2d(2048, channels, 1)

        # 头数和逐级空洞率参考文献 [35]，池化网格为演示选取，详见 README。
        self.mstb4 = MSTB(channels, heads, pool_size, dilations=(1, 3, 5))
        self.glfm3 = GLFM(channels)
        self.mstb3 = MSTB(channels, heads, pool_size, dilations=(3, 5, 7))
        self.glfm2 = GLFM(channels)
        self.mstb2 = MSTB(channels, heads, pool_size, dilations=(5, 7, 9))
        self.glfm1 = GLFM(channels)
        self.mstb1 = MSTB(channels, heads, pool_size, dilations=(7, 9, 11))
        self.head = SegmentationHead(channels, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        image_size = x.shape[-2:]
        c1, c2, c3, c4 = self.encoder(x)
        # 四路分别通过 1×1 卷积，统一到 C=512。以下假设 H、W 是 32 的倍数。
        p1, p2 = self.proj1(c1), self.proj2(c2)
        p3, p4 = self.proj3(c3), self.proj4(c4)

        d4 = self.mstb4(p4)  # [B, C, H/32, W/32]
        d3 = self.mstb3(self.glfm3(d4, p3))  # [B, C, H/16, W/16]
        d2 = self.mstb2(self.glfm2(d3, p2))  # [B, C, H/8,  W/8]
        d1 = self.mstb1(self.glfm1(d2, p1))  # [B, C, H/4,  W/4]
        logits = self.head(d1)
        return F.interpolate(logits, size=image_size, mode="bilinear", align_corners=False)


if __name__ == "__main__":
    import onnx
    import onnxruntime as ort

    torch.manual_seed(23)
    model = MSBANet(num_classes=3).eval()
    x = torch.randn(1, 3, 256, 256)
    onnx_path = Path(__file__).with_name("MSBANet.onnx")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"可训练参数量: {trainable_params / 1e6:.2f} M")  # 参数 41.46M

    # 只创建一次模型和输入。演示与导出都走完整的 MSBANet.forward。
    with torch.no_grad():
        output = model(x)
        print("输入形状", tuple(x.shape))
        print("输出形状", tuple(output.shape))
        print("左上角像素的各类别 logits", output[0, :, 0, 0])

        torch.onnx.export(
            model,
            (x,),
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
            external_data=False,  # 参数和计算图放入同一个 .onnx 文件
        )

    # 直接比较完整 logits，避免 argmax 隐藏数值差异。
    onnx.checker.check_model(str(onnx_path))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    result = session.run(["logits"], {"image": x.numpy()})[0]
    onnx_output = torch.from_numpy(result)
    torch.testing.assert_close(onnx_output, output, rtol=1e-4, atol=1e-5)
    print("ONNX 校验通过，最大绝对误差", (onnx_output - output).abs().max().item())
    print("导出位置", onnx_path)
