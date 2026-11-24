# DenseNet · Densely Connected Convolutional Networks

Gao Huang、Zhuang Liu、Laurens van der Maaten、Kilian Q. Weinberger，发表于 CVPR 2017。[会议论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Huang_Densely_Connected_Convolutional_CVPR_2017_paper.html) · [作者代码](https://github.com/liuzhuang13/DenseNet)

DenseNet 研究图像分类中的特征复用。同一个稠密块里，每层都能读取块入口和此前各层生成的特征图，只需学习少量新通道。论文在 CIFAR-10、CIFAR-100、SVHN 和 ImageNet 上检验了这种连接方式，并比较了分类误差、参数量和计算量。下面以 ImageNet 的 DenseNet-121 追踪一次完整前向计算。

## 从第一块读懂稠密连接

论文式 (2) 给出第 $\ell$ 层的计算，其中 $x_0$ 是当前块的入口，$x_\ell$ 是本层新算出的特征，方括号表示沿通道维拼接。

$$
x_\ell = H_\ell\!\left(\operatorname{concat}(x_0,x_1,\ldots,x_{\ell-1})\right)
$$

下面只画第一块的前三层。每条入边代表一组输入通道，进入同一层的多组通道先拼接，再交给该层的 $H_\ell$。

```mermaid
flowchart TD
    X0["块入口 x₀ · 64 通道"]
    X1["第 1 层生成 x₁ · 32 通道"]
    X2["第 2 层生成 x₂ · 32 通道"]
    X3["第 3 层生成 x₃ · 32 通道"]
    X0 --> X1
    X0 --> X2
    X1 --> X2
    X0 --> X3
    X1 --> X3
    X2 --> X3
```

例如，第 3 层读入 $64+32+32=128$ 个通道，生成 32 个新通道。拼接后，第 4 层就能读入 160 个通道。整个块内的空间尺寸始终是 $56\times56$。

| 论文概念 | 对应的 PyTorch 运算 | 读代码时看什么 |
| --- | --- | --- |
| 稠密连接，式 (2) | `new_features = layer(x)`，随后 `torch.cat(features, dim=1)` | `DenseLayer` 只返回本层新特征。`DenseBlock` 将其追加到列表，与块入口和此前所有输出拼接。 |
| 增长率 $k$ | 每层最后一个 `Conv2d` 的 `out_channels=growth_rate` | 若入口宽度为 $C_0$，第 $\ell$ 层读入 $C_0+(\ell-1)k$ 个通道，经过 $L$ 层后块输出 $C_0+Lk$ 个通道。 |
| 瓶颈 B | BN → ReLU → $1\times1$ 卷积，再接 BN → ReLU → $3\times3$ 卷积 | $1\times1$ 把输入投影到 $4k$，$3\times3$ 再生成 $k$ 个通道。若输入宽度小于 $4k$，第一个投影也可能扩宽。基本版只用后一组 BN、ReLU 和卷积。 |
| 压缩 C | `Conv2d(C, int(compression * C), 1)`，再做 `AvgPool2d(2, 2)` | 过渡层输出 $\lfloor\theta C\rfloor$ 个通道，池化将偶数高宽各减半。$\theta=1$ 时卷积在相同数量的通道之间重新组合特征，$\theta=0.5$ 时还将通道数减半并向下取整。 |

一个含 $L$ 层的块有 $1+2+\cdots+L=L(L+1)/2$ 条指向这些层的输入连接。每个 $H_\ell$ 都把多路输入拼成一个张量，一次计算出该层的新特征。过渡层会混合通道、改变分辨率，其输出成为下一块自己的 $x_0$。

## DenseNet-121 的前向数据流

表中形状采用 PyTorch 的 `[B, C, H, W]`。四个块各含 6、12、24、16 个稠密层，增长率均为 32。

| 阶段 | 主要计算 | 输出形状 |
| --- | --- | --- |
| 输入 | RGB 图像 | `[B, 3, 224, 224]` |
| 入口卷积 | $7\times7$，步幅 2，随后 BN、ReLU | `[B, 64, 112, 112]` |
| 最大池化 | $3\times3$，步幅 2 | `[B, 64, 56, 56]` |
| Dense Block 1 | $64+6\times32=256$ | `[B, 256, 56, 56]` |
| Transition 1 | $256\to128$，平均池化 | `[B, 128, 28, 28]` |
| Dense Block 2 | $128+12\times32=512$ | `[B, 512, 28, 28]` |
| Transition 2 | $512\to256$，平均池化 | `[B, 256, 14, 14]` |
| Dense Block 3 | $256+24\times32=1024$ | `[B, 1024, 14, 14]` |
| Transition 3 | $1024\to512$，平均池化 | `[B, 512, 7, 7]` |
| Dense Block 4 | $512+16\times32=1024$ | `[B, 1024, 7, 7]` |
| 分类头 | BN、ReLU，全局平均池化，展平 | `[B, 1024, 1, 1]` → `[B, 1024]` |
| 线性层 | 每张图得到 1000 个类别分数 | `[B, 1000]` |

名字中的 121 可以直接从表里数出来。四块共 58 个稠密层，每层含两个卷积。再计入入口卷积、三个过渡卷积和一个全连接层，深度为 $1+2\times58+3+1=121$。

## 论文中的其他配置

**ImageNet。** 表 1 的四种模型均使用瓶颈和压缩（DenseNet-BC）。在 `densenet_imagenet(depth=...)` 中选择深度即可。

| 深度 | 增长率 $k$ | 初始通道 $2k$ | 四个块的层数 | 分类头输入宽度 |
| --- | ---: | ---: | --- | ---: |
| 121 | 32 | 64 | 6 / 12 / 24 / 16 | 1024 |
| 169 | 32 | 64 | 6 / 12 / 32 / 32 | 1664 |
| 201 | 32 | 64 | 6 / 12 / 48 / 32 | 1920 |
| 161 | 48 | 96 | 6 / 12 / 36 / 24 | 2208 |

**CIFAR / SVHN。** 对 $32\times32$ 图像，入口使用步幅 1 的 $3\times3$ 卷积。三个等长的块依次在 $32\times32$、$16\times16$、$8\times8$ 上工作。每块有 $n$ 个稠密层时，基本版深度为 $3n+4$，带瓶颈的版本为 $6n+4$。例如，在本目录下可以创建以下两个模型。

```python
from model import densenet_small

cifar10 = densenet_small(depth=40, growth_rate=12, num_classes=10)
cifar100_bc = densenet_small(
    depth=100, growth_rate=12, num_classes=100, bottleneck=True, compression=0.5
)
```

论文在未使用数据增强的 CIFAR 和 SVHN 实验中，对首卷积以外的卷积输出使用 $p=0.2$ 的 dropout，对应 `drop_rate=0.2`。ImageNet 配置的 `drop_rate` 为 0。

## 与普通 CNN、ResNet 和 U-Net 的区别

| 结构 | 一层如何取得输入 | 跳跃连接的位置与作用 |
| --- | --- | --- |
| 顺序 CNN | $x_\ell=H_\ell(x_{\ell-1})$ | 只读取相邻上一层的输出。 |
| ResNet | 论文式 (1) 为 $x_\ell=H_\ell(x_{\ell-1})+x_{\ell-1}$ | 残差支路与捷径逐元素相加。使用恒等捷径时，参与相加的两个张量形状相同。 |
| DenseNet | $H_\ell$ 读取块内全部已有特征 | 同分辨率的旧特征保留各自的通道位置，每个稠密层追加 $k$ 个通道。 |
| U-Net | 解码器在对应尺度拼接编码器特征与上采样特征 | 跳跃连接跨越编码器和解码器，帮助恢复像素级的空间细节。 |

**阅读心得。** 可以用梯度验证“保留旧特征”这句话。设 `y = block(x)`，取块输出的前 `x.shape[1]` 个通道，`y[:, :x.shape[1]]` 恰好等于 `x`。如果只对这段切片求和，传回 `x` 的梯度处处为 1。如果损失还用到了后面的新通道，经各个 $H_\ell$ 回传的梯度也会累加到 `x`。这给出了稠密连接能缩短梯度路径的一个具体例子。

## 论文设定与实现选择

- 入口、瓶颈和过渡层的宽度按论文第 3 节及表 1 设置。小图基本版的入口用 16 通道，BC 版用 $2k$。单独启用 B 或 C 时，这份实现也使用 16 通道，此处是对消融配置的补全。
- ImageNet 的入口采用卷积、BN、ReLU、最大池化的顺序，最后一个块后加 BN 和 ReLU。这些细节参考作者实现。卷积使用 He 正态初始化，这里选择 `fan_in`，关闭卷积偏置，线性层偏置初始化为零。[作者模型代码](https://github.com/liuzhuang13/DenseNet/blob/master/models/densenet.lua)
- 论文在 ImageNet 的末端做 $7\times7$ 全局平均池化。本实现用 `AdaptiveAvgPool2d(1)` 对整个空间求平均，在表中的输入尺寸上两者等价。论文分类器的概率可由 `logits.softmax(dim=1)` 得到。`forward` 返回原始 logits，供 `CrossEntropyLoss` 或 ONNX 推理直接使用。

## 文件与运行

| 文件 | 内容 |
| --- | --- |
| `blocks.py` | `DenseLayer` 计算新特征，`DenseBlock` 拼接历史特征，`Transition` 压缩并下采样。 |
| `model.py` | 组装分类器，提供 ImageNet 和小图配置，包含演示与 ONNX 导出的共同入口。 |
| `README.md` | 论文笔记、公式、形状表和运行说明。 |

在仓库根目录执行以下命令。单独导入模型只依赖 PyTorch。

```bash
python -m pip install torch onnx onnxscript onnxruntime
python 22-DenseNet/model.py
```

演示固定随机种子，在 CPU 上创建一次 DenseNet-121 和一个 `[1, 3, 224, 224]` 张量。`model(image)` 与 `torch.onnx.export(model, (image,), ...)` 使用同一组随机权重、同一份输入和同一个处于 `eval()` 状态的 `forward`。两边都输出 `[1, 1000]` 的 logits。

脚本在同目录生成单文件 `densenet121.onnx`（opset 18，固定输入形状），可直接用 Netron 打开。导出时设置 `optimize=False`，方便查看块内的 `Concat` 节点。图中四个块共有 58 次沿通道轴（`axis=1`）的拼接。

导出后会自动检查 ONNX 结构。安装了 ONNX Runtime 时，脚本还会对同一张量推理，逐项比较全部 logits，容差为 `rtol=1e-4`、`atol=1e-5`。本次使用 PyTorch 2.9.1 和 ONNX Runtime 1.32.0 在 CPU 上得到的最大绝对误差约为 $1.1\times10^{-6}$。演示使用随机权重，论文分类精度需要训练权重和相应的评估数据。
