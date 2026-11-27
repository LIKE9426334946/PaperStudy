# EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks

Mingxing Tan、Quoc V. Le，发表于第 36 届国际机器学习大会（ICML 2019），PMLR 97，6105–6114 页。[论文主页与 PDF](https://proceedings.mlr.press/v97/tan19a.html)

如果给图像分类模型增加一倍计算预算，应该多堆几层、增加通道，还是提高输入分辨率？作者先搜索出一个小型网络 B0，再用同一个系数协调这三项变化，得到 B1–B7。以论文表 2 的 ImageNet 单模型结果为例，B0 用约 530 万参数和 0.39B FLOPs 达到 76.3% Top-1，B4 用约 1900 万参数和 4.2B FLOPs 达到 82.6%。本目录用随机权重演示网络结构和前向计算。

## 一张图经过 B0 时发生了什么

以下按 `EfficientNet.forward` 的执行顺序列出输出。张量采用 PyTorch 的 `[B, C, H, W]`，输入为一批 `[B, 3, 224, 224]` 的 RGB 图像。MBConv 后面的数字表示**块内部的通道扩展倍率**，重复次数另列一栏。

| 论文阶段 | 运算 | 重复次数 | 首块步幅 | 阶段输出 |
| --- | --- | ---: | ---: | --- |
| 1 | 入口卷积 3×3、BN、Swish | 1 | 2 | `[B, 32, 112, 112]` |
| 2 | MBConv1，3×3 | 1 | 1 | `[B, 16, 112, 112]` |
| 3 | MBConv6，3×3 | 2 | 2 | `[B, 24, 56, 56]` |
| 4 | MBConv6，5×5 | 2 | 2 | `[B, 40, 28, 28]` |
| 5 | MBConv6，3×3 | 3 | 2 | `[B, 80, 14, 14]` |
| 6 | MBConv6，5×5 | 3 | 1 | `[B, 112, 14, 14]` |
| 7 | MBConv6，5×5 | 4 | 2 | `[B, 192, 7, 7]` |
| 8 | MBConv6，3×3 | 1 | 1 | `[B, 320, 7, 7]` |
| 9 | 1×1 卷积、BN、Swish → 全局平均 → 展平、dropout → 全连接 | 1 | 1 | `[B, 1280, 7, 7]` → `[B, 1280]` → `[B, 1000]` |

7 个 MBConv 阶段共有 16 个块。各阶段只有首块使用表中的步幅，其余块的步幅都是 1。论文表 1 的分辨率列表示阶段**输入**，其中第 6 行印为 28×28。按作者发布的步幅，第 5 阶段首块已经把 28×28 降到 14×14，第 6 阶段在 14×14 上计算。上表给出代码实际产生的形状。[作者的阶段配置](https://github.com/tensorflow/tpu/blob/master/models/official/efficientnet/efficientnet_builder.py)

## 拆开一个 MBConv6

以第 3 阶段的**第一个块**为例。它接收 16 个通道，内部扩展到 $E=6\times16=96$ 个通道，最后输出 24 个通道。

| 操作 | 特征形状 | 对应计算 |
| --- | --- | --- |
| 1×1 扩展 | `[B, 16, 112, 112]` → `[B, 96, 112, 112]` | 逐点卷积混合输入通道，接 BN 和 Swish。MBConv1 直接跳过此步。 |
| 3×3 逐通道卷积 | `[B, 96, 112, 112]` → `[B, 96, 56, 56]` | `groups=96`，步幅 2。权重形状是 `[96, 1, 3, 3]`，每个核只读取一个通道。卷积后接 BN 和 Swish。 |
| SE 通道权重 | `[B, 96, 1, 1]` → `[B, 4, 1, 1]` → `[B, 96, 1, 1]` | 对每个通道求空间均值。两次 1×1 卷积之间使用 Swish，末尾用 sigmoid 产生权重。中间的 4 来自**块输入**的 $16/4$。 |
| 通道加权 | `[B, 96, 56, 56]` | `x * weights` 将每个权重广播到相应通道的全部位置。 |
| 1×1 线性投影 | `[B, 96, 56, 56]` → `[B, 24, 56, 56]` | 逐点卷积混合通道并接 BN，直接输出投影结果。 |

设逐通道卷积与激活后的特征为 $U$。对每张图，SE 计算各通道的均值 $z_c=\frac{1}{HW}\sum_{h,w}U_{c,h,w}$，再由两层带偏置的逐点卷积产生权重 $a=\sigma(W_2\,\mathrm{Swish}(W_1z+b_1)+b_2)$。最终 $\widetilde U_{c,h,w}=a_c U_{c,h,w}$。`SqueezeExcitation.forward` 里的 `mean`、`reduce`、`expand`、`sigmoid` 和乘法逐项对应这些操作。Swish 本身为 $x\,\sigma(x)$，用 `SiLU` 实现。

这个首块改变了通道数和分辨率，因此直接输出投影结果。第 3 阶段的**第二个块**输入输出均为 `[B, 24, 56, 56]`，步幅为 1，此时可以把块输入加回去。下图画的是第二个块在推理时的两处分支。

```mermaid
flowchart TD
    X["输入 x"] --> D["1×1 扩展与 3×3 逐通道卷积"]
    D --> G["空间均值与 SE 权重"]
    D --> M["逐通道相乘"]
    G --> M
    M --> P["1×1 线性投影与 BN"]
    P --> A["逐元素相加"]
    X --> A
```

训练时，有恒等捷径的块对每张图独立采样 $m\sim\mathrm{Bernoulli}(1-p)$，输出 $x+mF(x)/(1-p)$。推理时输出 $x+F(x)$。分类头的 dropout 作用于全局池化后的特征向量，两处正则化的作用位置不同。

## 复合缩放怎样改变模型

论文式 (1) 把网络写成连续的阶段。第 $i$ 阶段重复同一种结构 $L_i$ 次，代码用 `nn.Sequential(*blocks)` 顺序执行，每个块各自持有权重。式 (2) 固定各阶段的算子类型，在内存与计算预算内寻找使准确率最高的深度 $d$、宽度 $w$ 和分辨率 $r$。B0 本身来自单独的架构搜索，其目标为 $\mathrm{ACC}(m)\,[\mathrm{FLOPs}(m)/T]^{-0.07}$，目标计算量 $T$ 为 400M。`B0_STAGES` 记录这次搜索得到的结构。

式 (3) 用一个系数 $\phi$ 同时控制三个方向。普通卷积的计算量与 $H W C_\mathrm{in} C_\mathrm{out} k^2$ 成正比。高和宽各放大 $r$、输入和输出通道各放大 $w$，再把块数放大 $d$，计算量便大致乘以 $dw^2r^2$。

$$
d=\alpha^\phi,\qquad w=\beta^\phi,\qquad r=\gamma^\phi,\qquad
\alpha\beta^2\gamma^2\approx2.
$$

作者在基线上固定 $\phi=1$ 做小规模网格搜索，得到 $\alpha=1.2,\ \beta=1.1,\ \gamma=1.15$。据此，$\phi$ 每增加 1，预计计算预算约翻倍。逐通道卷积的通道成本呈线性增长，块数和通道数也需要取整，所以实际 FLOPs 会偏离估算。

| 缩放方向 | 代码怎样使用倍率 | B4 的例子 |
| --- | --- | --- |
| 深度 | `ceil(基础重复次数 × depth)` | 第 3 阶段由 2 块变为 $\lceil2\times1.8\rceil=4$ 块。 |
| 宽度 | `round_channels` 将目标通道对齐到 8 的倍数，向下舍入超过 10% 时再加 8。入口、各阶段输出和分类头卷积都使用该规则。 | 第 3 阶段的目标通道为 $24\times1.4=33.6$，实际取 32。 |
| 分辨率 | 由调用者按 `model.image_size` 构造图像。 | 输入从 224×224 提高到 380×380。 |

### 作者发布的 B0–B7 配置

`VARIANTS` 直接采用作者公布的离散值。举例来说，按连续公式取 $\phi=1$ 会得到宽度倍率 1.1 和约 258 像素的边长，而 B1 使用 1.0 和 240 像素。复现命名型号时可以直接查表。[作者的型号配置](https://github.com/tensorflow/tpu/blob/master/models/official/efficientnet/efficientnet_builder.py)

| 型号 | 宽度倍率 | 深度倍率 | 输入边长 | MBConv 总数 | 分类头 dropout |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 1.0 | 1.0 | 224 | 16 | 0.2 |
| B1 | 1.0 | 1.1 | 240 | 23 | 0.2 |
| B2 | 1.1 | 1.2 | 260 | 23 | 0.3 |
| B3 | 1.2 | 1.4 | 300 | 26 | 0.3 |
| B4 | 1.4 | 1.8 | 380 | 32 | 0.4 |
| B5 | 1.6 | 2.2 | 456 | 39 | 0.4 |
| B6 | 1.8 | 2.6 | 528 | 45 | 0.5 |
| B7 | 2.0 | 3.1 | 600 | 55 | 0.5 |

在本目录中可以这样选择型号，或单独观察式 (3) 的效果。`Scale.from_phi` 为连续实验把边长取到最近的整数像素，分类头 dropout 由调用者指定。

```python
from model import EfficientNet, Scale, VARIANTS

b4 = EfficientNet(VARIANTS["b4"])
scaled = EfficientNet(Scale.from_phi(1, dropout=0.2))
```

## 论文与代码中的实现细节

- **随机深度。** 默认 `drop_connect_rate=0.3`，取自论文第 5.2 节。第 $j$ 个 MBConv 的丢弃概率为 $0.3j/L$，其中 $j$ 从 0 开始，$L$ 是全部 MBConv 数。这一逐块调度来自作者代码。作者公开的构造器默认存活率为 0.8，可传 `drop_connect_rate=0.2` 对照。
- **边缘与归一化。** `ConvBNAct` 对步幅 2 复现 TensorFlow 的 `SAME` 填充，输出边长为 $\lceil H/2\rceil$，奇数个补位时多出的像素加在右侧或下侧。BN 使用 `eps=1e-3`，PyTorch 更新系数 0.01 对应 TensorFlow 给旧统计量的权重 0.99。
- **作者代码补充的常数。** SE 中间宽度取 $\max(1,\lfloor C_\mathrm{in}/4\rfloor)$。卷积权重按输出连接数做正态初始化，分类层按输出类别数做均匀初始化。这些细节、通道取整和各型号的 dropout 都可以在发布代码中核对。[配置来源](https://github.com/tensorflow/tpu/blob/master/models/official/efficientnet/efficientnet_builder.py) · [模块与初始化来源](https://github.com/tensorflow/tpu/blob/master/models/official/efficientnet/efficientnet_model.py)

## 与经典方法的区别及阅读心得

| 参照结构 | 对照同一特征块时可以观察什么 |
| --- | --- |
| ResNet-50 bottleneck | 残差分支先用 1×1 降维，再做普通 3×3 卷积，最后用 1×1 升维。MBConv6 先扩展到较宽的空间，逐通道卷积处理空间信息，再投影到较窄的输出。 |
| MobileNetV2 | 两者共用倒残差和线性瓶颈。EfficientNet-B0 在逐通道卷积之后加入 SE，采用 Swish，各阶段的核大小与重复次数来自搜索。后续型号联合缩放深度、宽度和输入分辨率。 |

读这篇论文时，可以分别跟踪两种“变宽”。第 3 阶段首块里的 `16 → 96 → 24` 说明单个块怎样工作。把 B0 换成 B4 后，同一阶段的输出从 24 变成 32、重复从 2 变成 4，描述的是整个模型怎样使用新增预算。这两个层次在代码中分别落在 `MBConv` 和 `EfficientNet.__init__`。

## 运行、导出与核对

在本目录运行。下面是实测的依赖组合。已有兼容 PyTorch 的环境可以保留现有安装，`onnxruntime` 用于导出后的数值核对。

```bash
python -m pip install torch==2.9.1 onnx==1.19.1 onnxscript==0.5.6 onnx-ir==0.1.12 onnxruntime==1.23.2
python model.py
```

`model.py` 的 `if __name__ == "__main__":` 入口只创建一次 `model` 和 `image`。先调用 `logits = model(image)`，再把这两个对象传入 `torch.onnx.export(model, (image,), ...)`。两次均使用 `eval()` 的权重与 `EfficientNet.forward`，输出同一个线性分类层的 logits。

默认在脚本旁生成单文件 `efficientnet_b0.onnx`，可直接用 Netron 打开。导出采用 opset 18，固定本次演示的输入形状，关闭可选的图优化以便对照模块。Netron 中的 Swish 可以展开为 `Sigmoid` 和 `Mul`。脚本先用 `onnx.checker` 检查图结构，安装 ONNX Runtime 后再以原始图像运行导出的文件，逐个比较全部 logits（`rtol=1e-4`，`atol=1e-7`）。

## 文件

| 文件 | 内容 |
| --- | --- |
| [README.md](README.md) | 论文笔记、张量形状和运行方式 |
| [blocks.py](blocks.py) | SAME 填充、卷积与 BN、SE、MBConv、分支随机深度 |
| [model.py](model.py) | 复合缩放、B0–B7 配置、分类器、前向演示、ONNX 导出与验证 |
