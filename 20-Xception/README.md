# Xception: Deep Learning with Depthwise Separable Convolutions

François Chollet（Google），IEEE Conference on Computer Vision and Pattern Recognition（CVPR 2017）。[会议论文](https://doi.org/10.1109/CVPR.2017.195) · [arXiv 全文](https://arxiv.org/abs/1610.02357)

普通 3×3 卷积同时学习邻域内哪些位置相关，以及哪些输入通道应组合起来。Inception 用多条分支部分拆开这两步。Xception 进一步假设，可以先在每个通道内独立提取空间特征，再学习如何组合通道。作者用这种卷积搭建了图 5 的分类网络。论文表 1 的单模型、单裁剪 ImageNet 结果中，Xception 的 Top-1 为 79.0%，Inception V3 为 78.2%。

## 跟着一张图读 forward

表中采用 PyTorch 的 `[B, C, H, W]`，输入为 `[B, 3, 299, 299]`。可分离卷积均采用 3×3 空间核，后接批归一化（BN）。

| 阶段 | model.py 中的位置 | 主要运算 | 输出形状 |
| --- | --- | --- | --- |
| 入口流，起始卷积 | `stem` | 两次普通 3×3 卷积，步幅分别为 2、1，各接 BN 和 ReLU | `[B, 32, 149, 149]` → `[B, 64, 147, 147]` |
| 入口流，第 1 块 | `entry1` | 可分离卷积 64 → 128 → 128，池化，与投影捷径相加 | `[B, 128, 74, 74]` |
| 入口流，第 2 块 | `entry2` | 可分离卷积 128 → 256 → 256，同样下采样 | `[B, 256, 37, 37]` |
| 入口流，第 3 块 | `entry3` | 可分离卷积 256 → 728 → 728，同样下采样 | `[B, 728, 19, 19]` |
| 中间流 | `middle_flow` | 8 个参数独立的残差块，每块做 3 次 728 → 728 的可分离卷积 | `[B, 728, 19, 19]` |
| 出口流，下采样 | `exit_down` | 第一次可分离卷积保持 728 通道，第二次升到 1024，随后池化并与投影捷径相加 | `[B, 1024, 10, 10]` |
| 出口流，通道扩展 | `exit_sep1`、`exit_sep2` | 两次可分离卷积，各在 BN 后做 ReLU | `[B, 1536, 10, 10]` → `[B, 2048, 10, 10]` |
| 分类头 | `global_pool`、`dropout`、`classifier` | 每个通道的 10×10 网格取均值，展平，经过 Dropout 和线性层 | `[B, 2048]` → `[B, num_classes]` |

图 5 的计数把一对 depthwise、pointwise 视为一层可分离卷积。主路径的 2 层普通卷积加上 34 层可分离卷积，共 36 层。它们组成 14 个模块，其中 12 个有残差连接。默认的 1000 类模型有 **22,855,952 个可训练参数**，与论文表 3 一致。

## 一个可分离卷积怎样计算

以 `entry1.sep1` 为例。输入具有 64 个通道，第一个卷积仍输出 64 张特征图，第二个卷积才生成 128 张。两次运算都保持空间尺寸。

| 运算 | PyTorch 权重形状 | 一个输出值读哪些输入 |
| --- | --- | --- |
| `depthwise`，3×3，`groups=64` | `[64, 1, 3, 3]` | 对应输入通道中的 3×3 邻域。每个通道有独立的核 |
| `pointwise`，1×1，`groups=1` | `[128, 64, 1, 1]` | 同一空间位置的全部 64 个通道。每个输出通道学一套混合系数 |

用 $D$ 和 $P$ 表示这两层的权重，省略批次下标。下面是按图 5 展开的计算式，$Y$ 随后送入 BN。

$$
Z_{c,h,w}=\sum_{i=-1}^{1}\sum_{j=-1}^{1}D_{c,i,j}\,X_{c,h+i,w+j}
$$

$$
Y_{o,h,w}=\sum_{c=1}^{C_{\mathrm{in}}}P_{o,c}\,Z_{c,h,w}
$$

普通 $k\times k$ 卷积需要 $k^2 C_{\mathrm{in}}C_{\mathrm{out}}$ 个卷积权重，深度可分离卷积需要 $k^2 C_{\mathrm{in}}+C_{\mathrm{in}}C_{\mathrm{out}}$ 个。上例分别为 **73,728** 和 **8,768**。代价是对于同一输入通道，所有输出通道共享它提取空间特征的那个 3×3 核。

**ReLU 放在哪里？** 图 5 中 depth multiplier 为 1，每个输入通道产生一张空间特征图。代码直接把 $Z$ 送入逐点卷积，保留其正负值。论文第 4.7 节在两步之间分别尝试了 ReLU 和 ELU。在该实验中，两步之间省去激活收敛更快、最终效果也更好。中间流的 ReLU 放在每次完整的可分离卷积之前。

## 两种残差块

- **下采样块 `DownsampleBlock`** 计算 $y=\operatorname{MaxPool}(F(x))+\operatorname{BN}(W_s * x)$。主分支 $F$ 含两次可分离卷积，捷径对原始输入做步幅为 2 的 1×1 投影。两路得到相同的通道数和空间尺寸，可以逐元素相加。第一个入口块直接接收起始卷积的 ReLU 输出，其余下采样块在主分支开头加 ReLU。
- **中间块 `MiddleBlock`** 计算 $y=x+F(x)$。三个「ReLU → 可分离卷积 → BN」串联，捷径直接传递原张量。8 个块分别学习参数，在同一 19×19 网格上扩大感受野。

## 与 Inception、ResNet 对照

| 结构 | 空间特征与通道如何交互 | 特征如何合并 |
| --- | --- | --- |
| 普通 3×3 卷积 | 每对输入、输出通道都有自己的 3×3 核 | 对所有输入通道的贡献求和 |
| Inception V3 的典型模块 | 多条分支先用 1×1 投影，再在各分支中做空间卷积，另可设池化分支 | 沿通道拼接各分支 |
| ResNet-50 瓶颈块 | 先用 1×1 降维，普通 3×3 同时处理空间和通道，再用 1×1 扩维 | 主分支与捷径相加 |
| Xception | 逐通道 3×3 处理空间，逐点 1×1 混合通道 | 残差块末尾逐元素相加 |

**阅读心得。** 对照论文图 4 和图 5，要留意运算的先后。图 4 从 Inception 推导出每个分支只有一个通道的极端情形，1×1 在前。图 5 实际采用的可分离卷积把 3×3 逐通道运算放在前面。读 Netron 时可以从第一对卷积的权重形状认出这一步，再沿捷径找到两路相加的位置。

## 复现取舍

- 入口、中间和出口各层的通道数、重复次数、残差与激活顺序取自论文图 5。分类头采用论文的 ImageNet 配置，第 4.3 节指定分类层前的 Dropout 概率为 0.5。JFT 实验还比较过额外的全连接隐藏层。
- 论文图中省略了填充和 BN 的超参数。参照 Keras 实现，起始两个 3×3 卷积使用 `valid`，可分离卷积保持尺寸，下采样池化采用 `same`。例如边长 74 时，第一个池化窗口取下标 0、1、2，最后一个窗口覆盖 72、73，输出边长 37。卷积偏置均关闭。BN 使用 `eps=1e-3`，PyTorch 的 `momentum=0.01` 对应保留 99% 旧统计量。[Keras 模型源码](https://github.com/keras-team/keras/blob/master/keras/src/applications/xception.py) · [BN 参数](https://keras.io/api/layers/normalization_layers/batch_normalization/)
- 输出采用 PyTorch 的 logits 约定，可直接传给 `CrossEntropyLoss`。需要单标签分类概率时可计算 `logits.softmax(dim=1)`。演示采用 PyTorch 默认随机初始化，输出值用于核对实现。

## 运行与 ONNX 核对

从仓库根目录运行。示例已在 CPU 环境验证，使用 PyTorch 2.8.0、ONNX 1.19.1、ONNX Script 0.7.2 和 ONNX Runtime 1.23.2。

```bash
python -m pip install torch onnx onnxscript onnxruntime
cd 20-Xception
python model.py
```

`model.py` 的主程序只创建一次 `model` 和 `image`。先运行 `logits = model(image)` 打印形状和前五个值，再用 `torch.onnx.export(model, (image,), ...)` 导出同一个 `forward`。两步都处于 `eval()` 和 `torch.no_grad()`，BN 使用运行统计量，Dropout 关闭。

生成的单文件 `xception.onnx` 位于 `model.py` 同目录。图使用 opset 18，输入固定为 `[1, 3, 299, 299]`，输出为 `[1, 1000]`。脚本用 `onnx.checker` 检查图结构。装有 ONNX Runtime 时，还使用同一个输入逐项比对全部 logits（`rtol=1e-4, atol=1e-6`）。本次 CPU 验证的最大绝对误差为 `3.725e-9`。

用 Netron 打开导出文件，可以数到 34 个 `group > 1` 的卷积、4 个最大池化和 12 次残差加法。本次导出保留了独立的 BN 节点。卷积前的 `Shape`、`CastLike` 和 `Expand` 为关闭偏置的卷积构造全零偏置，沿 `Conv` 的第一个输入可以追踪图像特征。

| 文件 | 内容 |
| --- | --- |
| [model.py](model.py) | 完整分类模型、前向演示、ONNX 导出与输出校验 |
| [blocks.py](blocks.py) | 深度可分离卷积、BN 和两种残差块的计算 |
| [README.md](README.md) | 论文笔记、公式、各层形状及复现说明 |
