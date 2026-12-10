"""Xception 图 5 的 ImageNet 分类模型。直接运行可比较 PyTorch 与 ONNX 的输出。"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__:
    from .blocks import DownsampleBlock, MiddleBlock, SeparableConvBN, batch_norm
else:
    from blocks import DownsampleBlock, MiddleBlock, SeparableConvBN, batch_norm


class Xception(nn.Module):
    """输入为 NCHW 图像，输出每个类别的原始分数（logits）。"""

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, bias=False),
            batch_norm(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, bias=False),
            batch_norm(64),
            nn.ReLU(),
        )

        # 入口流在每个残差块的第一次可分离卷积处增加通道。
        self.entry1 = DownsampleBlock(64, 128, 128, start_with_relu=False)
        self.entry2 = DownsampleBlock(128, 256, 256)
        self.entry3 = DownsampleBlock(256, 728, 728)
        self.middle_flow = nn.Sequential(*(MiddleBlock() for _ in range(8)))

        # 出口流先保持 728 通道，第二次可分离卷积才升至 1024 通道。
        self.exit_down = DownsampleBlock(728, 728, 1024)
        self.exit_sep1 = SeparableConvBN(1024, 1536)
        self.exit_sep2 = SeparableConvBN(1536, 2048)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.5)  # 论文第 4.3 节，ImageNet 实验
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, image: Tensor) -> Tensor:
        # Entry flow，从 [B, 3, 299, 299] 开始
        x = self.stem(image)  # [B, 32, 149, 149] → [B, 64, 147, 147]
        x = self.entry1(x)    # [B, 128, 74, 74]
        x = self.entry2(x)    # [B, 256, 37, 37]
        x = self.entry3(x)    # [B, 728, 19, 19]

        # Middle flow，八个参数独立的块，每个块都有自己的恒等捷径
        x = self.middle_flow(x)  # [B, 728, 19, 19]

        # Exit flow，图 5 的最后两次 ReLU 都位于可分离卷积及 BN 之后
        x = self.exit_down(x)          # [B, 1024, 10, 10]
        x = F.relu(self.exit_sep1(x))  # [B, 1536, 10, 10]
        x = F.relu(self.exit_sep2(x))  # [B, 2048, 10, 10]
        x = self.global_pool(x).flatten(1)  # [B, 2048]
        return self.classifier(self.dropout(x))  # [B, num_classes]


if __name__ == "__main__":
    from importlib.util import find_spec

    import onnx

    torch.manual_seed(20)
    model = Xception().eval()
    image = torch.randn(1, 3, 299, 299)
    onnx_path = Path(__file__).with_name("xception.onnx")

    with torch.no_grad():
        logits = model(image)
        print(f"输入 {tuple(image.shape)} → logits {tuple(logits.shape)}")
        print("前 5 个 logits", logits[0, :5].tolist())

        # 直接导出刚才运行的实例，复用同一张图像和 Xception.forward。
        torch.onnx.export(
            model,
            (image,),
            str(onnx_path),
            input_names=["image"],
            output_names=["logits"],
            opset_version=18,
            dynamo=True,
            optimize=False,  # 便于在 Netron 中分别查看卷积和 BN
            external_data=False,
        )

    onnx.checker.check_model(str(onnx_path))
    print(f"ONNX 结构检查通过，已保存到 {onnx_path}")

    if find_spec("onnxruntime") is not None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        result = session.run(["logits"], {"image": image.numpy()})[0]
        onnx_logits = torch.from_numpy(result)
        torch.testing.assert_close(onnx_logits, logits, rtol=1e-4, atol=1e-6)
        max_error = (onnx_logits - logits).abs().max().item()
        print(f"{logits.numel()} 个 logits 均通过校验，最大绝对误差 {max_error:.3e}")
