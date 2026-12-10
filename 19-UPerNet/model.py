"""UPerNet 的五任务前向。直接运行可演示推理、导出 ONNX 并核对输出。"""

from pathlib import Path

import torch
from torch import Tensor, nn

if __package__:
    from .blocks import (
        DenseHead, FeaturePyramid, PyramidPooling, ResNet50Encoder,
        SceneHead, TextureHead, conv_bn_relu, resize_like,
    )
    from .broden import NUM_PART_CHANNELS
else:
    from blocks import (
        DenseHead, FeaturePyramid, PyramidPooling, ResNet50Encoder,
        SceneHead, TextureHead, conv_bn_relu, resize_like,
    )
    from broden import NUM_PART_CHANNELS


TASKS = ("scene", "object", "part", "material", "texture")


class UPerNet(nn.Module):
    """场景输出图像级 logits，四个密集头输出步幅 4 的 logits。"""

    def __init__(
        self,
        *,
        scene_classes: int = 365,
        object_classes: int = 336,
        part_channels: int = NUM_PART_CHANNELS,
        material_classes: int = 26,
        texture_classes: int = 47,
        fpn_channels: int = 512,
    ) -> None:
        super().__init__()
        self.encoder = ResNet50Encoder()
        self.ppm = PyramidPooling(2048, fpn_channels)
        self.fpn = FeaturePyramid(fpn_channels)
        self.fusion = conv_bn_relu(4 * fpn_channels, fpn_channels, 3)
        self.scene_head = SceneHead(fpn_channels, scene_classes)
        self.object_head = DenseHead(fpn_channels, object_classes)
        self.part_head = DenseHead(fpn_channels, part_channels)
        self.material_head = DenseHead(fpn_channels, material_classes)
        self.texture_head = TextureHead(texture_classes)

    def forward(self, image: Tensor, tasks: tuple[str, ...] | None = None) -> dict[str, Tensor]:
        """默认一次输出五个头。训练时可按当前数据源的标注选择任务。"""
        active = set(TASKS if tasks is None else tasks)
        if not active or active.difference(TASKS):
            raise ValueError(f"tasks 应从 {TASKS} 中选择至少一项")

        # 论文的第二阶段只用小图和 C2，后续编码器、PPM、FPN 全部跳过。
        if active == {"texture"}:
            with torch.no_grad():
                c2 = self.encoder.forward_c2(image)
            return {"texture": self.texture_head(c2)}

        c2, c3, c4, c5 = self.encoder(image)  # 步幅 4、8、16、32
        p5 = self.ppm(c5)                    # [B,D,H5,W5]，D 默认为 512
        outputs = {}
        if "scene" in active:
            outputs["scene"] = self.scene_head(p5)  # [B,365]

        need_fusion = "object" in active or "part" in active
        if need_fusion or "material" in active:
            levels = self.fpn(c2, c3, c4, p5, all_levels=need_fusion)
            p2 = levels[0]
            if need_fusion:
                # 四层对齐到 P2，沿通道拼成 [B,4D,H2,W2]，再压回 D。
                aligned = [p2] + [resize_like(level, p2) for level in levels[1:]]
                fused = self.fusion(torch.cat(aligned, dim=1))
                if "object" in active:
                    outputs["object"] = self.object_head(fused)
                if "part" in active:
                    outputs["part"] = self.part_head(fused)
            if "material" in active:
                outputs["material"] = self.material_head(p2)

        if "texture" in active:
            outputs["texture"] = self.texture_head(c2)  # 头内 detach，保留 C2 的局部信息
        return outputs


if __name__ == "__main__":
    from importlib.util import find_spec

    import onnx

    torch.manual_seed(19)
    model = UPerNet().eval()
    image = torch.randn(1, 3, 256, 256)
    onnx_path = Path(__file__).with_name("upernet.onnx")

    with torch.no_grad():
        outputs = model(image)
        print("输入", tuple(image.shape))
        for name, logits in outputs.items():
            print(f"{name:8s} {tuple(logits.shape)}  首个 logit = {logits.flatten()[0].item():.6f}")

        # 原样传入刚才的模型与输入，调用同一 forward，保留相同的五个原始输出。
        torch.onnx.export(
            model,
            (image,),
            str(onnx_path),
            input_names=["image"],
            output_names=list(TASKS),
            opset_version=17,
            dynamo=False,
        )

    onnx.checker.check_model(str(onnx_path))
    print(f"ONNX 结构检查通过：{onnx_path}")
    if find_spec("onnxruntime") is not None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        results = session.run(list(TASKS), {"image": image.numpy()})
        for name, value in zip(TASKS, results):
            actual = torch.from_numpy(value)
            torch.testing.assert_close(actual, outputs[name], rtol=1e-4, atol=2e-5)
            error = (actual - outputs[name]).abs().max().item()
            print(f"{name:8s} 全部 logits 通过对照，最大绝对误差 {error:.3e}")
