# ConvNeXt · A ConvNet for the 2020s

Zhuang Liu、Hanzi Mao、Chao-Yuan Wu、Christoph Feichtenhofer、Trevor Darrell、Saining Xie。发表于 IEEE/CVF Conference on Computer Vision and Pattern Recognition（CVPR 2022），第 11976–11986 页。[论文](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html) · [补充材料](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Liu_A_ConvNet_for_CVPR_2022_supplemental.pdf) · [作者代码](https://github.com/facebookresearch/ConvNeXt)

作者从 ResNet-50 出发，先更新训练方法，再逐项改变网络结构，观察纯卷积网络能在多大程度上追上 Swin Transformer。最终的 ConvNeXt 用 **7×7 逐通道卷积聚合空间邻域，用两层逐点映射混合通道**，并保留四个分辨率不同的阶段。论文表 1 在 ImageNet-1K、224×224 设置下报告 ConvNeXt-T 的 Top-1 为 82.1%，Swin-T 为 81.3%，两者的计算量均约为 4.5G FLOPs。

## 一张图怎样经过 ConvNeXt-T

以下是 `model(image)` 的执行顺序。$B$ 是批量大小，输入为 RGB 图像。阶段内部的块保持形状，相邻阶段之间的独立卷积负责缩小空间尺寸并增加通道。

| 位置 | 实际运算 | 输出形状 |
| --- | --- | --- |
| 输入 | 一批 224×224 图像 | `[B, 3, 224, 224]` |
| Stem | 4×4 卷积，步幅 4，再沿通道做 LayerNorm。每个输出位置对应一个 4×4 图像块 | `[B, 96, 56, 56]` |
| Stage 1 | 3 个 96 通道的残差块 | `[B, 96, 56, 56]` |
| Stage 2 | LayerNorm → 2×2 卷积，步幅 2 → 3 个残差块 | `[B, 192, 28, 28]` |
| Stage 3 | LayerNorm → 2×2 卷积，步幅 2 → 9 个残差块 | `[B, 384, 14, 14]` |
| Stage 4 | LayerNorm → 2×2 卷积，步幅 2 → 3 个残差块 | `[B, 768, 7, 7]` |
| 全局平均池化 | `x.mean(dim=(2, 3))`，每个通道的 49 个位置取平均 | `[B, 768]` |
| 分类头 | LayerNorm → Linear，每个类别得到一个 logit | `[B, 1000]` |

`model.forward_stages(image)` 返回表中 Stage 1–4 的四张特征图，`forward` 取最后一张用于分类。如果输入换成分割实验常用的 256×256 图像，四张图的边长依次为 64、32、16、8。论文在 ADE20K 上将这些多尺度特征接入 UPerNet 解码器，第 4 节给出分割结果。

## 拆开 Stage 1 的第一个残差块

以 `[B, 96, 56, 56]` 为例，对照图 4 和 `ConvNeXtBlock.forward` 阅读。

| 代码 | 结果形状 | 这一步读取哪些信息 |
| --- | --- | --- |
| `depthwise(x)` | `[B, 96, 56, 56]` | `groups=96`，权重为 `[96, 1, 7, 7]`。每个通道独立读取周围 7×7 个位置，边界补 3 圈零 |
| `permute(0, 2, 3, 1)` → `norm` | `[B, 56, 56, 96]` | 把通道移到末维，在每张图的每个位置单独对 96 个通道归一化 |
| `expand` → `GELU` | `[B, 56, 56, 384]` | 对每个位置的 96 维向量使用同一个线性层，扩展到 384 维 |
| `project` → `x * gamma` | `[B, 56, 56, 96]` | 压回 96 维，再用 96 个可学习系数分别缩放各通道 |
| `permute(0, 3, 1, 2)` → `shortcut + drop_path(x)` | `[B, 96, 56, 56]` | 恢复 NCHW，和原输入逐元素相加 |

**空间混合。** 对单张图，第 $c$ 个输出通道在 $(h,w)$ 处的值可写为

$$
u_{c,h,w}=b_c+\sum_{i=-3}^{3}\sum_{j=-3}^{3}K_{c,i,j}\,x_{c,h+i,w+j}.
$$

式中只对空间偏移 $i,j$ 求和。以 96 通道为例，逐通道卷积的卷积核共有 $96\times 7^2=4{,}704$ 个权重，同样输入、输出通道数的普通 7×7 卷积需要 $96\times 96\times 7^2=451{,}584$ 个权重。

**通道混合。** 在同一位置取 $C$ 维向量 $u$，计算 $v=\mathrm{LN}_C(u)$。这里的均值、方差取自当前向量的 $C$ 个数。两次逐点映射给出

$$
f=W_2\,\mathrm{GELU}(W_1v+b_1)+b_2,\qquad
W_1\in\mathbb{R}^{4C\times C},\quad W_2\in\mathbb{R}^{C\times 4C}.
$$

`nn.Linear` 作用在 NHWC 的最后一维，在所有 $(h,w)$ 共享参数，等价于图 4 中的两次 1×1 卷积。中间维度 $C\to4C\to C$ 构成倒置瓶颈。大核卷积位于扩张之前，所以它只在 $C$ 个通道上执行。

**残差与随机深度。** 在推理模式下，块输出 $y=x+\gamma\odot f$，其中 $\gamma$ 是初始值为 $10^{-6}$ 的逐通道 Layer Scale。训练时，若某块的丢弃概率为 $p$，每张图独立采样 $m\sim\mathrm{Bernoulli}(1-p)$，输出 $y=x+\frac{m}{1-p}(\gamma\odot f)$。同一张图的所有位置和通道共享该掩码。代码将各块的 $p$ 从 0 线性增加到 `drop_path_rate`。这些公式把论文图示和补充材料中的操作展开为与代码对应的计算。

## 五种分层模型

第 3 节给出的配置共用同一种残差块。修改 `ConvNeXt(variant="small")` 中的名称即可切换。

| 型号 | `variant` | 各阶段块数 | 各阶段输出通道 | 论文表 1 参数量 |
| --- | --- | --- | --- | ---: |
| ConvNeXt-T | `tiny` | 3, 3, 9, 3 | 96, 192, 384, 768 | 29M |
| ConvNeXt-S | `small` | 3, 3, 27, 3 | 96, 192, 384, 768 | 50M |
| ConvNeXt-B | `base` | 3, 3, 27, 3 | 128, 256, 512, 1024 | 89M |
| ConvNeXt-L | `large` | 3, 3, 27, 3 | 192, 384, 768, 1536 | 198M |
| ConvNeXt-XL | `xlarge` | 3, 3, 27, 3 | 256, 512, 1024, 2048 | 350M |

论文第 3.2 节还用全程维持同一分辨率的 isotropic 模型与 ViT 做对照。本目录实现上表五种分层主模型。

## 和 ResNet、Swin 对照阅读

| 设计 | ResNet-50 | Swin-T | ConvNeXt-T |
| --- | --- | --- | --- |
| 图像入口 | 7×7 步幅 2 卷积，再做最大池化 | 4×4 Patch Embedding | 4×4 步幅 4 卷积，再做 LayerNorm |
| 空间信息怎样交流 | 瓶颈中间的普通 3×3 卷积 | 在窗口内根据输入计算注意力权重，交替移动窗口 | 每个通道用学到的 7×7 核滑过整张特征图 |
| 块内的通道和激活 | 1×1 降维，3×3 计算，1×1 升维，多处使用 ReLU | 注意力子层和带 GELU 的 MLP 子层各有一条残差连接 | 两次逐点映射之间使用一次 GELU，整个块共用一条残差连接 |
| 进入下一阶段 | 在首个残差块中用步幅 2 下采样，同时投影捷径 | Patch Merging 合并相邻的 2×2 个位置 | 独立的 LayerNorm 与 2×2 步幅 2 卷积 |

**阅读心得。** 图 2 中，先改用 AdamW、延长训练并调整增强等配方，ResNet-50 的 Top-1 已由 76.1% 升到 78.8%。再看结构改动时，应当以更新配方后的基线为起点。对照图 3 也能看出，大核的代价取决于它用在哪里。把逐通道卷积移到通道扩张之前，同样的 7×7 空间运算只需要处理原来四分之一的通道。

## 实现细节与运行方式

- Stem 后、三次阶段间下采样前、全局池化后放置 LayerNorm，遵循论文第 2.6 节。`eps=1e-6` 和用 NHWC 上的 `Linear` 表达逐点卷积，参照作者的 PyTorch 实现。`LayerNorm2d` 用轴置换复用 `nn.LayerNorm`。[作者模型代码](https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py)
- 权重初始化有一处出处差异。CVPR 补充材料表 5 的截断正态参数写为 `0.2`，作者发布的代码取 `std=0.02`。本实现按表 5 使用 `std=0.2`，卷积与线性层偏置初始化为零。Tiny 演示取表 5 的 ImageNet-1K 随机深度上限 0.1，并调用 `eval()` 进行推理。[补充材料表 5](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Liu_A_ConvNet_for_CVPR_2022_supplemental.pdf) · [作者初始化代码](https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py)

模型类只依赖 PyTorch。运行导出示例还需要 `onnx`、`onnxscript`，数值校验使用 `onnxruntime`。本次在 CPU 上验证的版本分别为 PyTorch 2.8.0、ONNX 1.19.1、ONNX Script 0.7.2、ONNX Runtime 1.23.2。在装有 PyTorch 的环境中，可从仓库根目录运行以下命令。

```bash
python -m pip install onnx onnxscript onnxruntime
cd 24-ConvNeXt
python model.py
```

脚本固定种子 24，生成一张 `[1, 3, 224, 224]` 随机图像，用随机初始化的 Tiny 打印 `[1, 1000]` 输出的形状和前五个 logits。随后 `torch.onnx.export` 直接接收刚才的 `model` 和 `image`。两步都在评估模式和同一个 `torch.no_grad()` 上下文中调用相同的 `forward`。脚本在本目录生成单文件 `convnext_tiny.onnx`，使用固定的演示输入尺寸和 opset 18。

`onnx.checker` 检查图结构。安装 `onnxruntime` 后，脚本还会把同一张图交给 ONNX Runtime，按浮点容差 `rtol=1e-4, atol=2e-5` 逐项检查 1000 个 logits。本次 CPU 验证的最大绝对误差为 `2.074e-5`。用 Netron 打开导出的图，可以找到 1 个入口卷积、3 个阶段间下采样卷积和 18 个 7×7 逐通道卷积。块内的两个逐点映射在 PyTorch 中写作 `Linear`，导出图中可沿矩阵乘法和偏置加法查看。

| 文件 | 阅读内容 |
| --- | --- |
| `README.md` | 论文笔记、张量形状、公式和运行说明 |
| `model.py` | 五种配置、四阶段主干、分类头，以及共用模型和输入的前向演示与 ONNX 导出 |
| `blocks.py` | 通道 LayerNorm、DropPath、7×7 逐通道卷积和倒置瓶颈残差块 |
