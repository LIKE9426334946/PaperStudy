# UPerNet · 统一感知解析

**Unified Perceptual Parsing for Scene Understanding**。Tete Xiao、Yingcheng Liu、Bolei Zhou、Yuning Jiang、Jian Sun，前三位作者贡献相同。发表于 ECCV 2018，页码 418–434。[会议论文](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Tete_Xiao_Unified_Perceptual_Parsing_ECCV_2018_paper.php) · [arXiv](https://arxiv.org/abs/1807.10221) · [作者实现](https://github.com/CSAILVision/unifiedparsing)

同一张客厅照片可以有五种标注。整张图属于“客厅”，一个像素位于“沙发”上，它可能属于“坐垫”，材质是“织物”，表面呈现“针织”纹理。UPerNet 为这五个问题共享一个编码器，再按任务需要的空间细节和上下文选择特征。论文将具有不同标注的多个数据源整理为 Broden+，使各任务可以分批学习。

## 一次前向如何产生五个输出

以下形状对应 `model.py` 的默认演示。输入为 `[1,3,256,256]`，金字塔宽度 $D=512$。先看 `blocks.py` 中的编码器，再看 `UPerNet.forward` 中各任务取用的特征。

| 步骤 | 实际运算 | 输出形状 |
| --- | --- | --- |
| ResNet-50 | 三层 $3\times3$ 的 stem 和最大池化，随后四个残差阶段分别有 3、4、6、3 个 Bottleneck | C2 `[1,256,64,64]`，C3 `[1,512,32,32]`，C4 `[1,1024,16,16]`，C5 `[1,2048,8,8]` |
| 金字塔池化 PPM | 将 C5 与四路上下文特征沿通道拼接，再卷积得到 P5 | `[1,4096,8,8] → [1,512,8,8]` |
| 特征金字塔 FPN | 从 P5 开始向上采样，与同尺度的编码器特征逐元素相加，再分别读出 P4、P3、P2 | P4 `[1,512,16,16]`，P3 `[1,512,32,32]`，P2 `[1,512,64,64]` |
| 四层融合 | 将 P3、P4、P5 对齐到 P2，与 P2 沿通道拼接，用 $3\times3$ 卷积融合 | `[1,2048,64,64] → [1,512,64,64]` |

| 输出名 | 分类器从哪里取特征 | 输出 logits |
| --- | --- | --- |
| `scene` 场景 | P5 → $3\times3$ 卷积 → 全局平均 → 线性分类器 | `[1,365]` |
| `object` 物体 | 四层融合特征 → 独立的 $3\times3$ 卷积 → $1\times1$ 分类器 | `[1,336,64,64]` |
| `part` 部件 | 同一份融合特征 → 部件专属卷积和分类器 | `[1,427,64,64]`，按所属物体分组 |
| `material` 材质 | P2 → 材质专属卷积和分类器，保留空间细节和自顶向下的语义 | `[1,26,64,64]` |
| `texture` 纹理 | C2 → 四层 $3\times3$ 卷积，每层 128 通道 → $1\times1$ 分类器 | `[1,47,64,64]` |

Broden+ 的物体头有 335 个物体类和 1 个未标注通道。材质头沿用发布版标签编号 0–25，其中 0 表示未标注。四张空间输出均取原生步幅 4。生成与输入等大的物体掩膜时，先插值类别分数，再沿类别维取最大值的索引。

```python
from torch.nn import functional as F

scores = outputs["object"]
pixel_scores = F.interpolate(scores, size=image.shape[-2:], mode="bilinear", align_corners=False)
object_mask = pixel_scores.argmax(dim=1)  # [B,H,W]
```

## PPM 与 FPN 分别融合什么

**PPM 在同一张 C5 上看不同范围。** 对 $s\in\{1,2,3,6\}$，把整幅特征划成 $s\times s$ 个网格。$s=1$ 的分支覆盖整图，$s=6$ 的分支保留更细的空间分区。各分支池化后先双线性插值回 C5 的高宽，再通过 $1\times1$ 卷积、BN、ReLU。原始 C5 也进入拼接，$3\times3$ 卷积将 4096 个通道压到 512。

论文第 3 节引用 PSPNet 的金字塔池化。作者公开代码在整张特征图的区域 $[0,W_5]\times[0,H_5]$ 上使用 Precise RoI Pooling。`precise_grid_pool` 用 PyTorch 展开这个算子。以高度为例，长度为 $\Delta=H_5/s$ 的第 $k$ 个区间对第 $i$ 行的权重为

$$
(A_h)_{ki}=\frac{1}{\Delta}\int_{k\Delta}^{(k+1)\Delta}\max(1-|u-i|,0)\,du.
$$

宽度矩阵 $A_w$ 同理。每个通道的二维网格为 $A_h C_5 A_w^\top$。`_bin_weights` 用插值基函数在区间两端的积分之差计算权重，边界外的采样值按 0 处理。即使 `8×8` 特征要池化为 `3×3` 或 `6×6`，每个网格覆盖的分数像素也有确定的权重。在 Netron 中，两次 `MatMul` 对应沿高、宽的池化。[作者的 PPM](https://github.com/CSAILVision/unifiedparsing/blob/c0b2ae1e5aee233f5dc61c5cf9b9e1302cb27111/models/models.py) · [原始池化算子](https://github.com/CSAILVision/unifiedparsing/tree/c0b2ae1e5aee233f5dc61c5cf9b9e1302cb27111/lib/nn/prroi_pool)

**FPN 将深层上下文送回高分辨率特征。** 用 $R_i$ 表示插值到 $C_i$ 的实际高宽，$L_i$ 表示 $1\times1$ 侧向投影，$S_i$ 表示 $3\times3$ 输出卷积。对应 `FeaturePyramid.forward` 的计算为

$$
M_5=P_5,\qquad M_i=L_i(C_i)+R_i(M_{i+1}),\qquad P_i=S_i(M_i),\quad i=4,3,2.
$$

看 P4 这一层，`m4` 继续传向 C3，`smooth4(m4)` 产生供任务使用的 P4。物体和部件再共享一次跨层融合。下式中的 $\Vert$ 表示 `torch.cat(..., dim=1)`。

$$
F=\mathrm{ConvBNReLU}_{3\times3}\bigl(P_2\,\Vert\,R_2(P_3)\,\Vert\,R_2(P_4)\,\Vert\,R_2(P_5)\bigr).
$$

## 不同标注怎样产生训练信号

1. **每个批次抽取一个数据源。** 第一阶段按数据源规模采样。ADE20K 可提供场景、物体和部件标注，Pascal 的相应标注用于物体和部件，OpenSurfaces 提供局部材质标注。`model(image, tasks=("material",))` 只经过材质所需的网络层。物体、材质的交叉熵按有效像素数取平均，`broden.masked_cross_entropy` 默认忽略标签 0。场景分类可使用 `ignore_index=-1` 忽略缺失标签。
2. **部件在所属物体内部竞争。** 论文表 1 统计 77 类带部件标注的物体和 152 个部件类别。发布版为每个物体建立一个局部分类组，每组都包括自己的背景。例如“椅子腿”和“桌子腿”可以映射到同一个全局部件名，各自的概率却在椅子组、桌子组内归一化。把 77 组连续排放得到 **427 个通道**。`broden.part_loss` 按组切分 logits，只在对应物体且具有部件标注的像素上计算交叉熵，组内 0 是有效背景。解码时先由物体预测选择组，在组内取 `argmax`，再用 `PARTS_BY_OBJECT` 将组内结果映射成全局部件 ID。[作者发布的物体与部件映射](https://github.com/CSAILVision/unifiedparsing/blob/c0b2ae1e5aee233f5dc61c5cf9b9e1302cb27111/meta_file/joint_dataset/object_part_hierarchy.csv)
3. **单独微调纹理头。** 第二阶段将 DTD 纹理小图缩放到约 `64×64`。只有图像级标签，作者要求输出网格的每个位置都预测这个标签。`broden.texture_loss` 将标签广播到 `16×16` 的纹理网格，再求交叉熵。`TextureHead` 在 C2 处调用 `detach()`。训练后将普通大小的图像送入，同一组卷积便能在各个位置给出纹理预测。

下面是第二阶段的一个前向示例。将共享编码器置于评估模式也能固定其 BatchNorm 统计量。

```python
from broden import texture_loss

model.eval()
model.texture_head.train()
texture_scores = model(texture_patches, tasks=("texture",))["texture"]
loss = texture_loss(texture_scores, image_labels)  # 每张小图一个类别 ID
```

论文的学习率为 $\mathrm{lr}(t)=0.02(1-t/T)^{0.9}$，其中 $T$ 为总迭代数。代码表达式为 `0.02 * (1 - step / total_steps) ** 0.9`。原实验使用 ImageNet 预训练主干和跨 GPU 同步 BN。这里使用普通 `BatchNorm2d` 和随机初始化，便于在 CPU 上逐层阅读和导出。三层 stem 与 PPM 的池化细节取自作者代码，四层 128 通道的纹理头取自论文图 4。固定尺寸导出与返回原生分辨率 logits 是本实现的接口选择。

## 与经典方法的区别和阅读心得

| 已有方法 | UPerNet 对相关结构的使用 |
| --- | --- |
| PSPNet 在最高层使用多尺度池化 | 将 PPM 输出作为 FPN 的起点。整图上下文通过侧向融合到达步幅 4 的特征 |
| 原始 FPN 在多个尺度分别放置检测预测头 | 物体与部件分割先把四层对齐到同一网格，再联合预测每个像素 |
| U-Net 在各级解码时拼接编码器跳连 | UPerNet 的自顶向下路径先逐元素相加，四个尺度的集中拼接发生在任务头之前 |

论文表 2 给出了在 ADE20K 上使用 ResNet-50 的物体分割消融。固定步幅 4，FPN 的 mIoU 为 35.26%，加入 PPM 后为 40.13%，再融合四个尺度后为 41.22%。前后两次增益分别是 4.87 和 1.09 个百分点。读图 4 时可以分别追踪这两步，再比较 P2 上的材质头和融合特征上的物体头，就能看出作者怎样为不同标注选择特征。上述数值均来自论文实验。

阅读表 3 时还要看每列的评估方式。物体和材质在有效像素上统计准确率和 mIoU，单类 $\mathrm{IoU}=TP/(TP+FP+FN)$。部件的 mIoU-bg 计入背景区域中的误报，先在每个物体内平均各部件 IoU，再平均各物体。场景与纹理报告图像级 top-1，其中纹理的图像类别由预测网格中出现次数最多的类别决定。

## 运行、导出和核对

在本目录中运行以下命令。`onnxruntime` 用于逐元素对照，`upernet.onnx` 会在 `model.py` 旁生成，可用 Netron 打开。

```bash
python -m pip install torch onnx onnxruntime
python model.py
```

`if __name__ == "__main__"` 中只构造一次 `model` 和 `image`。`model.eval()` 下先执行 `outputs = model(image)`，再将原实例和 `(image,)` 交给 `torch.onnx.export`。两次都走默认五任务前向，输出名称、顺序、原始 logits 一致。示例导出固定 `[1,3,256,256]`、opset 17 的图。PyTorch 前向按实际输入高宽对齐各层特征。

实测环境为 PyTorch 2.7.1 CPU、ONNX 1.19.1、ONNX Runtime 1.23.2。ONNX 结构检查通过。以脚本中的随机种子 19 运行，五个输出逐元素比对的最大绝对误差约为 `7.45e-8`（纹理头）。脚本使用 `rtol=1e-4, atol=2e-5` 核对全部 logits。

| 文件 | 对照阅读的内容 |
| --- | --- |
| `model.py` | 五个任务的特征来源、按标注选择路径、前向演示和同模型 ONNX 导出 |
| `blocks.py` | ResNet 残差块、连续网格池化、PPM、FPN、分类头和纹理梯度截断 |
| `broden.py` | 77 个物体的部件映射、有效像素损失、按物体分组的部件损失及纹理弱监督 |
| `README.md` | 与图 4、表 1、表 2 对照的结构、张量形状及实验解读 |
