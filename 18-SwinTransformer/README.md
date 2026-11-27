# Swin Transformer: Hierarchical Vision Transformer using Shifted Windows

Ze Liu、Yutong Lin、Yue Cao、Han Hu、Yixuan Wei、Zheng Zhang、Stephen Lin、Baining Guo，发表于 ICCV 2021。[会议论文](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html) · [本次附件对应的 arXiv v2](https://arxiv.org/abs/2103.14030v2)

一张 $224\times224$ 图像切成 $4\times4$ 的图块后，有 3,136 个 token。如果每一层都让所有 token 两两计算注意力，第一层的每个头就要生成一张 $3136\times3136$ 的分数矩阵。Swin 让每个头先在 $7\times7$ 的局部窗口内计算，再在下一层移动窗口边界，使上一层分属不同窗口的 token 有机会相互作用。三个 Patch Merging 层逐步降低分辨率，形成可供分类、检测和分割使用的四尺度骨干。这里实现骨干和 ImageNet 分类头。

## 跟踪一次 Swin-T 的前向计算

入口接收 PyTorch 常用的 `[B, C, H, W]`。进入骨干后使用 `[B, H, W, C]`，这样 `LayerNorm(C)` 可以直接沿每个 token 的通道维计算。表中的窗口数按单张图像统计。

| `model(image)` 的计算顺序 | 空间操作 | 块数 / 头数 | 窗口数 | 输出形状 |
| --- | --- | --- | ---: | --- |
| 输入 | RGB 图像 | — | — | `[B, 3, 224, 224]` |
| Patch Embedding | 每个 $4\times4\times3$ 图块的 48 个值线性投影到 96 维，再做 LN | — | — | `[B, 56, 56, 96]` |
| Stage 1 | 保持网格尺寸 | 2 / 3 | 64 | `[B, 56, 56, 96]` |
| Stage 2 | 合并 $2\times2$ 邻域，再计算注意力块 | 2 / 6 | 16 | `[B, 28, 28, 192]` |
| Stage 3 | 同上 | 6 / 12 | 4 | `[B, 14, 14, 384]` |
| Stage 4 | 同上 | 2 / 24 | 1 | `[B, 7, 7, 768]` |
| 分类头 | 最后一次 LN，沿高和宽全局平均，再做 `Linear(768, 1000)` | — | — | `[B, 768] → [B, 1000]` |

`model.forward_stages(image)` 返回上表的四个阶段输出。接入你自己的分割解码器时，对每个输出做 `feature.permute(0, 3, 1, 2)` 即可得到卷积常用的 NCHW 布局。分类入口 `model(image)` 取第四阶段计算 logits。

## 两个相邻的块怎样交换信息

沿水平方向看，常规窗口可以覆盖第 0–6 列和第 7–13 列。第 6、7 列虽然相邻，却分在两个窗口里。下一个块把窗口边界移动 3 个 token，一个新窗口覆盖第 3–9 列，这两列便能直接计算注意力。若循环移位使图像最左端和最右端凑进同一个计算窗口，掩码会屏蔽这种跨图像边界的配对。论文图 2 展示窗口的划分，图 4 展示循环移位及其还原。

| 模块 | 在代码中跟踪的运算 |
| --- | --- |
| `PatchEmbedding` | `Conv2d(kernel_size=4, stride=4)` 等价于对每个不重叠图块使用同一线性投影。 |
| `window_partition` / `window_reverse` | `reshape → permute → reshape` 在二维网格和 `[B × 窗口数, 49, C]` 之间重排 token。 |
| `make_window_mask` | 先在原图坐标上给真实的移位窗口编号，再对编号做同样的 `roll` 和分窗。计算窗口内编号不同的位置互相屏蔽。 |
| `WindowAttention` | 投影出 Q、K、V，拆头，计算缩放点积，添加相对位置偏置，应用掩码、softmax，与 V 相乘，拼头并投影。 |
| `SwinTransformerBlock` | 交替采用 W-MSA 和 SW-MSA。移位块先向左上 `roll`，注意力后拼回网格并向右下 `roll` 还原。两条残差分支分别经过注意力和 MLP。 |
| `DropPath` | 训练时按样本丢弃残差分支，推理时原样传递分支输出。 |
| `PatchMerging` | 按左上、左下、右上、右下拼接四个 token。从 $4C$ 投影到 $2C$，网格高宽各减半。归一化顺序见下文。 |

以 Stage 1 为例，单张图像划为 64 个窗口，每个窗口有 49 个 token。Q、K、V 拆头后各为 `[64B, 3, 49, 32]`，注意力权重为 `[64B, 3, 49, 49]`。在默认输入的 Stage 4，整张 $7\times7$ 特征图已经是一个窗口，两个块均可覆盖全部 49 个 token。

## 公式与 PyTorch 运算

**计算量，论文式 (1)、(2)。** 设阶段网格为 $h\times w$，通道数为 $C$，窗口边长为 $M$。两种注意力的投影代价相同，差别来自 QK 的点积和权重对 V 的聚合。

$$
\Omega(\mathrm{MSA})=4hwC^2+2(hw)^2C
$$

$$
\Omega(\mathrm{W\text{-}MSA})=4hwC^2+2M^2hwC
$$

固定 $M$、$C$ 时，窗口注意力随 token 数 $hw$ 线性增长。默认 Stage 1 每个头的分数元素由全局注意力的 $3136^2$ 个减少到 $64\times49^2$ 个，正好缩小 64 倍。这一比例只针对分数矩阵。

**残差，论文式 (3)。** 每个块执行以下两步。相邻两块的 $\mathcal A$ 依次取 W-MSA、SW-MSA，对应论文中的四行更新。

$$
\hat z=z+\mathcal A(\mathrm{LN}(z)),\qquad
z_{\mathrm{out}}=\hat z+\mathrm{MLP}(\mathrm{LN}(\hat z)).
$$

在 `SwinTransformerBlock.forward` 中，第一个加法发生在窗口还原后，第二个加法发生在 `Linear(C, 4C) → GELU → Linear(4C, C)` 后。每个块保持输入形状。

**窗口注意力，论文式 (4)。** 对单个窗口中的单个头，$Q,K,V\in\mathbb R^{M^2\times d}$。代码额外写出的 $A$ 是图 4 的加性掩码，可见位置为 0，屏蔽位置为 $-\infty$。

$$
P=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d}+B_{\mathrm{rel}}+A\right),\qquad Y=PV.
$$

`(q * scale) @ k.transpose(-2, -1)` 计算缩放点积，`masked_fill` 屏蔽分数，`softmax(dim=-1)` 沿 key 维归一化，`weights @ v` 聚合内容。相对位置取 query 坐标减 key 坐标。行、列坐标差都位于 $[-M+1,M-1]$，可编码为下面的查表索引。

$$
i=(\Delta r+M-1)(2M-1)+(\Delta c+M-1).
$$

每个头只学习 $(2M-1)^2$ 个偏置值。$M=7$ 时 `relative_position_bias_table` 为 `[169, heads]`，固定索引 `relative_position_index` 为 `[49, 49]`。两个 token 对只要具有相同位移，就在同一个头中共享偏置。注意力分数中的内容项仍取决于各自的 Q 和 K。

## 模型变体与实现取舍

| `variant` | 首阶段宽度 | 四阶段块数 | 四阶段头数 |
| --- | ---: | --- | --- |
| `"T"` | 96 | 2、2、6、2 | 3、6、12、24 |
| `"S"` | 96 | 2、2、18、2 | 3、6、12、24 |
| `"B"` | 128 | 2、2、18、2 | 4、8、16、32 |
| `"L"` | 192 | 2、2、18、2 | 6、12、24、48 |

- **论文设定。** 四个变体沿用 §3.3 的深度、通道数、每头 32 维、MLP 扩张倍数 4 和默认窗口边长 7。分类头采用附录 A2.1 的全局平均池化和线性分类器。
- **Patch Merging 的归一化顺序。** 正文 §3.1 说明拼接后将 $4C$ 投影到 $2C$。上传版本的附录表 7 将算子列为「concat $2\times2$、线性投影、LN」，因此默认按这个顺序运行，即在 $2C$ 上归一化。作者公开的 v1 分类代码先在 $4C$ 上归一化再投影。`SwinTransformer(norm_before_reduction=True)` 可按作者代码的顺序阅读。两种次序的参数形状和数值不同。[作者的 v1 实现](https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py)
- **边界处理。** 论文 §3.2 的脚注 4 提到在特征图右侧、下侧补齐窗口。本实现额外约定，输入图块和图块合并遇到不整除时也在右、下补零。窗口注意力屏蔽有效 token 到填充 token 的连接，在反向移位后裁去窗口填充。新尺寸在构造时指定，例如 `SwinTransformer(image_size=(256, 256))`。这样可以预先生成各阶段的掩码。
- **工程细节。** 最后的 LN、QKV 合并投影及线性层的截断正态初始化参考作者代码。随机深度概率沿网络深度线性增长，演示默认最大值为 Swin-T 的 0.2。若对照附录 A2.1 的 ImageNet-1K 训练设置，S、B 可分别传入 `drop_path_rate=0.3`、`0.5`。演示使用 `eval()` 和随机初始化权重，输出用于检查前向计算。

## 与经典模型对照

| 模型 | 特征如何交换信息 | 与下游任务的衔接 |
| --- | --- | --- |
| 原始 ViT-B/16 | 每层在同一分辨率上计算全局注意力，所有图块可直接交互 | 原始分类器读取分类 token |
| ResNet | 局部卷积和残差块逐层扩大感受野，跨阶段降低分辨率 | 四阶段特征可用于特征金字塔，分类可用全局平均池化 |
| Swin-T | 两层交替的窗口让边界两侧交换信息，Patch Merging 改变尺度 | 四阶段特征可接解码器，分类时平均最后一阶段的 token |

**阅读心得。** 读图 3 时，可以分别跟踪「第 6 列能否看到第 7 列」和「$56\times56$ 何时变为 $28\times28$」。第一个变化发生在同一阶段内的移位块，第二个变化发生在阶段交界处的 Patch Merging。对于图像分割，从每个阶段的最后一个块取特征，就能同时保留供解码器恢复边界的高分辨率特征和深层的低分辨率特征。

## 运行演示、导出与核对

在仓库根目录执行以下命令。已有 PyTorch 环境可以先对照版本，再安装导出和数值核对所需的依赖。

```bash
cd 18-SwinTransformer
python -m pip install torch==2.8.0 onnx==1.18.0 onnxscript==0.5.7 onnx-ir==0.1.12 onnxruntime==1.22.1
python model.py
```

`model.py` 的主入口先用 `model(image)` 算出 logits，再把同一个处于 `eval()` 状态的模型和同一个 `image` 传给 `torch.onnx.export`。两次都调用 `SwinTransformer.forward`。脚本在当前工作目录写出 `swin_t.onnx`，可用 Netron 打开。示例 ONNX 固定输入为 `[1, 3, 224, 224]`，唯一输出为 `[1, 1000]`。脚本还执行 ONNX 结构检查，用 ONNX Runtime 的 CPU 后端对同一输入推理，逐元素比较全部 logits（`rtol=1e-4, atol=1e-5`），并打印最大绝对误差。用上述版本在 CPU 上运行本例，1000 个 logits 的最大绝对误差为 `3.204e-7`。

| 文件 | 内容 |
| --- | --- |
| [model.py](model.py) | 四种骨干配置、四阶段前向、分类头、演示和 ONNX 导出及核对 |
| [blocks.py](blocks.py) | 图块嵌入与合并、分窗与还原、掩码、相对位置偏置、窗口注意力和残差块 |
| [README.md](README.md) | 论文笔记、公式与张量形状对照、运行方式 |
