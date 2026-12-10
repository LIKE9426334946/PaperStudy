# 04-MSBANet｜遥感图像语义分割中的多尺度边界感知网络

**[Multi-scale boundary-aware network for remote sensing image semantic segmentation](https://doi.org/10.1038/s41598-025-33943-2)**

Keyi Shan、Li Tan、Yibo Li、Tan Jia · *Scientific Reports* **16**, 3797 (2026)

一张航拍图里，车辆只占少量像素，屋顶横跨大片区域，树冠与低矮植被之间还缺少清晰的分界线。**MSBANet 在解码时分三步处理这个问题**。MSTB 在每一级结合远处的语义和附近的纹理，GLFM 在上采样时选择要保留的浅层细节，UBAM 在分类前利用初步预测的熵调整特征。整个网络输出与输入等大的逐像素类别分数。

这是按论文图 1–4 编写的 PyTorch 参考实现。默认使用完整的 ResNet-50 和 512 通道解码器，权重随机初始化。下文区分论文报告的实验结果与本地的程序验证。

## 1. 运行与文件导航

在本目录执行以下命令。示例使用 Python 3.12，版本按本次 CPU 验证环境列出。

```bash
python -m pip install torch==2.8.0 onnx==1.19.1 onnxscript==0.5.6 onnx-ir==0.1.12 onnxruntime==1.23.2
python model.py
```

入口只创建一次 `model` 和 `x`。在 `eval()` 和 `torch.no_grad()` 下先执行 `output = model(x)`，再调用 `torch.onnx.export(model, (x,), ...)`。两次均经过相同的 `forward`，包含初步预测、熵计算和末次上采样。脚本在本目录生成单文件 `MSBANet.onnx`，执行 ONNX 结构检查，再将**原输入**送入 ONNX Runtime，比较全部 393,216 个 logits。

| 文件 | 建议阅读顺序 |
| --- | --- |
| [model.py](model.py) | 从 `MSBANet.forward` 看四级编码特征如何进入解码器，再看分割头、演示和导出代码 |
| [encoder.py](encoder.py) | 看 `Bottleneck` 中的 1×1、3×3、1×1 卷积和投影捷径 |
| [blocks.py](blocks.py) | 按图 2–4 对照 `MultiScaleMHSA`、`MConvGLU`、`MSTB`、`GLFM`、`UBAM` |
| [metrics.py](metrics.py) | 对照式 (1)–(6) 检查区域与边界指标，独立于推理图 |
| [README.md](README.md) | 记录张量形状、模块推导、实现取舍和实验解读 |

**验证范围**　演示固定随机种子 23，使用 FP32 和 `[1, 3, 256, 256]` 输入。当前实现有 41,470,546 个参数。ONNX 采用 opset 18、固定输入形状，`external_data=False` 将权重放入同一文件，`optimize=False` 便于查看 BN 等节点。实测最大绝对误差约为 `1.12e-7`，通过 `rtol=1e-4, atol=1e-5` 的逐元素检查。不同后端有浮点舍入差异。用 Netron 打开生成的文件即可查看网络。

PyTorch 前向也验证了 `[1, 3, 255, 321]`，输出为 `[1, 6, 255, 321]`。若要导出其他尺寸，修改入口里唯一的 `x` 并重新运行。只使用 PyTorch 前向时，可以直接导入 `MSBANet`，无需安装 ONNX 相关依赖。

## 2. 对照图 1 读完整前向

令批量为 $B$，解码通道为 $C=512$，类别数为 $K=6$。编码器保留四级输出，移除全局分类头。每个 $P_i$ 都由对应的 $C_i$ 单独经过 1×1 卷积得到。第一层从 256 通道扩到 512，第二层保持 512，最后两层降到 512。

```mermaid
flowchart TD
    X["三通道影像"] --> C1["C1 · 1/4"]
    C1 --> C2["C2 · 1/8"]
    C2 --> C3["C3 · 1/16"]
    C3 --> C4["C4 · 1/32"]
    C4 -->|P4| D4["MSTB 4"]
    D4 --> F3["GLFM 3"]
    C3 -->|P3| F3
    F3 --> D3["MSTB 3"]
    D3 --> F2["GLFM 2"]
    C2 -->|P2| F2
    F2 --> D2["MSTB 2"]
    D2 --> F1["GLFM 1"]
    C1 -->|P1| F1
    F1 --> D1["MSTB 1"]
    D1 --> H["初步分类、UBAM、重新分类"]
    H --> Y["上采样至原图大小"]
```

以下是演示输入的实际输出形状。表中省去批量维，解码部分从最后一行向上读。

| 层级 | 编码器 $C_i$ | 投影 $P_i$ | 解码计算 | 解码器 $D_i$ |
| --- | --- | --- | --- | --- |
| 1/4 | 256 × 64 × 64 | 512 × 64 × 64 | `mstb1(glfm1(d2, p1))` | 512 × 64 × 64 |
| 1/8 | 512 × 32 × 32 | 512 × 32 × 32 | `mstb2(glfm2(d3, p2))` | 512 × 32 × 32 |
| 1/16 | 1024 × 16 × 16 | 512 × 16 × 16 | `mstb3(glfm3(d4, p3))` | 512 × 16 × 16 |
| 1/32 | 2048 × 8 × 8 | 512 × 8 × 8 | `mstb4(p4)` | 512 × 8 × 8 |

分割头接收 $D_1$，初步预测为 `[B, 6, 64, 64]`，熵图为 `[B, 1, 64, 64]`。经过 UBAM 后特征仍为 `[B, 512, 64, 64]`。最后的分类卷积和双线性上采样输出 `[B, 6, 256, 256]`。用 `logits.argmax(dim=1)` 可得到 `[B, 256, 256]` 类别图。

## 3. 图 2 的两种多尺度计算

### MultiScaleMHSA 让每个位置查询压缩后的上下文

设 $X$ 的形状为 $[B,C,h,w]$，$N=hw$。图 2 左边有三条路径。

1. **通道分支**对 $X$ 做全局平均池化，经过 FC、1×1 卷积、ReLU6、1×1 卷积和 sigmoid，得到 $[B,C,1,1]$ 的权重 $a$。它控制哪些通道值得保留。
2. **上下文分支**先将 $X$ 投影到 $C/4$ 通道。三个分支各做 3×3 空洞逐通道卷积和 1×1 逐点卷积，相加后再用 1×1 卷积融合，得到 $T$。将 $X\odot T$ 自适应平均池化到 $S\times S$，记为 $U$。
3. **查询分支**保留 $X$ 的全部 $N$ 个位置。$Q$ 来自 $X$，$K$ 和 $V$ 来自 $U$。这里的 $K$ 表示键矩阵。

设头数为 $A$，每头宽度 $d=C/A$，上下文长度 $M=S^2$。对每个头执行下式，softmax 沿最后一维计算。

$$
Q_i \in \mathbb{R}^{N\times d},\qquad
K_i,V_i \in \mathbb{R}^{M\times d},\qquad
Z_i=\operatorname{softmax}\left(\frac{Q_i K_i^\top}{\sqrt d}\right)V_i
$$

$$
\operatorname{MHSA}(X)=W_o\operatorname{Concat}(Z_1,\ldots,Z_A)+X\odot a
$$

以 `mstb1` 为例，`q` 的形状为 `[1, 16, 4096, 32]`，`k` 和 `v` 均为 `[1, 16, 64, 32]`。每头的注意力矩阵从全分辨率自注意力的 `4096 × 4096` 缩到 `4096 × 64`，元素数为原来的 1/64。查询数量没有改变，合并各头后可以直接恢复 64 × 64 空间网格。

### MConvGLU 用不同大小的卷积核生成门控信号

左右两次线性投影分别得到 $U=W_gX$ 和 $V=W_vX$。图 2 右侧的三路均处理同一个 $U$。每个核逐通道卷积，结果相加后激活，逐像素调节 $V$。

$$
G=\operatorname{GELU}\bigl(\operatorname{DW}_3(U)+\operatorname{DW}_5(U)+\operatorname{DW}_7(U)\bigr)
$$

$$
\operatorname{MConvGLU}(X)=X+W_p(G\odot V)
$$

`nn.Linear` 作用于最后一维，因而代码先把 NCHW 排成 NHWC。卷积需要 NCHW，门控分支会再换回去。三个分支都保持 $C$ 个通道，最后一个 Linear 统一混合通道。MHSA 的三路改变**空洞率**，这里的三路改变**核尺寸**。

按图 2 中间的路径，整个 MSTB 的计算为

$$
Y=X+\operatorname{BN}_1(\operatorname{MHSA}(X)),\qquad
D=Y+\operatorname{BN}_2(\operatorname{MConvGLU}(Y)).
$$

图 2 右侧的 MConvGLU 内部还有一次残差相加。本实现按两幅图的连线同时保留内外残差，便于逐条核对。论文没有给出独立的代数定义来消除这一处歧义。

## 4. 图 3 的 GLFM 如何选择跳跃特征

以从 1/8 恢复到 1/4 为例。把深层 $D_2$ 双线性上采样到 $P_1$ 的实际尺寸，记为 $U$。拼接得到 $J=[U,P_1]$，此时有 1024 个通道。

$$
a_c=\sigma(W_c\operatorname{GAP}(J)),\qquad
a_s=\sigma(W_dU+W_sP_1)
$$

$$
D_{\text{fused}}=W_f(J\odot a_c)\odot a_s
$$

| 中间量 | 演示形状 | 作用 |
| --- | --- | --- |
| `joined` | `[1, 1024, 64, 64]` | 同时保留深层语义和浅层纹理 |
| `channel` | `[1, 1024, 1, 1]` | 每个通道一个权重，整幅图共享 |
| `fused` | `[1, 512, 64, 64]` | 将筛选后的两路特征投影回 512 通道 |
| `spatial` | `[1, 1, 64, 64]` | 每个位置一个权重，由两路特征共同决定 |

## 5. 图 4 的 UBAM 到底放大了哪些像素

设初步分类结果为 $z$，类别数为 $K$。代码用 `log_softmax` 计算 $\log p$，再取指数得到 $p$，避免直接对极小的概率取对数。按每个像素分别计算

$$
p_k=\operatorname{softmax}(z)_k,\quad H=-\sum_{k=1}^{K}p_k\log p_k,\quad
a=1-\frac{H}{\log K},\quad F'=F+F\odot a.
$$

| 六分类下的预测 | 熵 $H$ | 权重 $a$ | 特征增益 $1+a$ |
| --- | --- | --- | --- |
| 六类等概率 | $\log 6$ | 0 | 1 倍 |
| 两类各占一半，其余为 0 | $\log 2$ | 约 0.613 | 约 1.613 倍 |
| 单类概率趋于 1 | 趋于 0 | 趋于 1 | 趋于 2 倍 |

**论文中的方向冲突值得注意。** 第 5 页写到为高不确定性区域赋更大权重，图 4 却明确写出 `1 - entropy / max_entropy`，第 6 页开头也描述了高置信度区域获得较大权重。这里采用图 4，并将最大熵解释为理论上界 $\log K$。因此均匀预测处保留原特征，低熵处得到更大的残差增益。不能从该公式直接推断高熵边界被放大得更多。

`SegmentationHead` 先用 1×1 卷积得到初步 logits，计算熵后用独立的 3×3 卷积对邻域特征重新分类。这个实现选择让相邻位置的置信度能影响当前分类。若只把同一个像素的所有 logits 乘上同一个正数，该像素的 argmax 会保持不变。

## 6. 原文与实现选择

论文方法部分没有逐项指定下列参数。表中选择便于复核计算过程，无法据此断定作者训练时的设置。

| 位置 | 论文给出的信息 | 参考实现的选择 |
| --- | --- | --- |
| 编码器 | 正文指定 ResNet-50，图 1 的各阶段均标 ×4 | 采用标准的 `[3, 4, 6, 3]` 个瓶颈块，下采样步长放在 3×3 卷积 |
| MHSA | 三路空洞可分离卷积、池化、通道分支和多头注意力 | 参考文献 [35] 的 [CMTFNet 实现](https://github.com/DrWuHonglin/CMTFNet/blob/db47c3880a021e60c2cc57b6be99f97e05e82ff6/models/CMTFNet.py) 选 16 头、4 倍通道缩减，按由深到浅的顺序将四组空洞率 `(1,3,5)`、`(3,5,7)`、`(5,7,9)`、`(7,9,11)` 用于四个 MSTB |
| 上下文和投影 | 图 2 给出 AdaptivePool 和两路注意力输入 | 示例最深层为 8 × 8，统一选 8 × 8 池化网格。Q、K、V 和输出均用独立 1×1 卷积投影 |
| MConvGLU | 两个 Linear 分支、三种核、加法、激活、乘法与残差 | 门控隐藏宽度取 512，激活取 GELU，残差按第 3 节展开 |
| GLFM | 通道调制与两路共同生成的空间引导 | 通道分支使用 1×1 卷积，空间分支输出单通道。所有上采样均为双线性插值，`align_corners=False` |
| 分割头 | 图 4 需要输入特征和预测图 | 增加独立的初步分类与最终分类卷积。默认输出六类，二分类使用 `num_classes=2`，避免单通道 softmax 恒为 1 |

论文训练使用 1024 × 1024 图块。演示缩小到 256 × 256，四级主干、四个 MSTB、三个 GLFM 和 UBAM 全部保留。

## 7. 式 (1)–(6) 与指标代码

令 $M$ 是按数据集累加的混淆矩阵，行表示真值，列表示预测。$TP_k=M_{kk}$，第 $k$ 列去掉对角线得到 $FP_k$，第 $k$ 行去掉对角线得到 $FN_k$，其余计数之和为 $TN_k$。以下用 $\operatorname{mean}_k$ 表示逐类算完后取算术平均。

| 原文 | 计算 | `metrics.py` 中的结果 |
| --- | --- | --- |
| (1) OA | $\sum_k TP_k / \sum_k (TP_k+FP_k+TN_k+FN_k)$ | `OA_eq1` 保留原排版。另用 `OA` 给出 $\mathrm{tr}(M)/\sum_{ij}M_{ij}$ |
| (2) mIoU | $\operatorname{mean}_k TP_k/(TP_k+FP_k+FN_k)$ | `mIoU` |
| (3) Precision | $P=\operatorname{mean}_k TP_k/(TP_k+FP_k)$ | `precision` |
| (4) Recall | $R=\operatorname{mean}_k TP_k/(TP_k+FN_k)$ | `recall` |
| (5) F1 | $2PR/(P+R)$ | `F1_eq5` 先平均精确率、召回率再取调和平均。`mean_F1` 先求每类 F1 再平均 |
| (6) BIoU | 真值内边界带与预测内边界带的交集像素数除以并集像素数 | `boundary_iou` 对指定类别计算 |

**式 (1) 的分母需要单独检查。** 对单标签多分类，每个类别的 $TP+FP+TN+FN$ 都等于有效像素总数。若按原式对六个类别求和，预测全对也只能得到 $1/6$。常规像素准确率应读取 `OA`，全对时为 1。

对于式 (6)，记 $B_G=G_d\cap G$、$B_P=P_d\cap P$。实现用方形邻域腐蚀得到掩码的内核，再用原掩码减去内核得到内边界带。论文未给出确切带宽，示例取 `width=1` 像素。图像外视作背景，两张边界图都为空时约定 BIoU 为 1。区域指标默认对全部类别取平均，分母为零的类别贡献 0。论文表 3 只逐项展示五类，直接比较结果前需要确认背景和缺失类的统计口径。

```python
import torch
from metrics import boundary_iou, confusion_matrix, region_metrics

# 小例子共有 5 个有效像素，其中 4 个分类正确。
target = torch.tensor([[[0, 0, 0], [0, 1, 255]]])
pred = torch.tensor([[[1, 0, 0], [0, 1,   0]]])
matrix = confusion_matrix(pred, target, num_classes=2, ignore_index=255)
scores = region_metrics(matrix)  # OA = 0.8，OA_eq1 = 0.4，mIoU = 0.625

# 取同一个类别的二值图，在没有忽略像素的区域内比较边界。
mask = torch.zeros(1, 9, 9, dtype=torch.bool)
mask[:, 1:8, 1:8] = True
shifted = mask.roll(1, dims=-1)
print(boundary_iou(shifted, mask, width=1))  # 12 / 36 = 1/3
```

## 8. 与经典方法的区别及阅读心得

| 对照方法 | 典型操作 | MSBANet 中对应的改变 |
| --- | --- | --- |
| U-Net | 上采样后拼接同尺度编码特征，再做卷积 | GLFM 先做通道选择，再根据深浅两路特征生成空间权重 |
| 标准视觉 Transformer | 所有位置互相计算注意力，前馈层逐位置混合通道 | 多尺度卷积和池化构造 K、V，前馈层通过三路逐通道卷积引入局部信息 |
| 单尺度 ConvGLU | 固定 3×3 核生成门控 | 并行 3×3、5×5、7×7 后求和，保留逐像素门控 |
| 常见单次分类头 | 直接从解码特征得到 logits | 先根据初步预测计算熵，调整特征后重新分类 |

**论文表 1 的消融结果**如下，单位为百分数，只列均值。表内数字来自原论文，本次未在这两个数据集上训练。

| 组合 | Vaihingen mIoU | Vaihingen BIoU | Potsdam mIoU | Potsdam BIoU |
| --- | ---: | ---: | ---: | ---: |
| 基线 | 82.54 | 52.25 | 85.93 | 50.01 |
| 仅加 MSTB | 83.74 | 54.32 | 86.53 | 51.61 |
| 仅加 GLFM | 82.93 | 51.97 | 86.45 | 49.55 |
| 仅加 UBAM | 82.92 | 53.41 | 86.41 | 50.91 |
| MSTB + GLFM | 83.96 | 55.21 | 86.80 | 52.31 |
| MSTB + GLFM + UBAM | **84.63** | **56.54** | **87.15** | **52.90** |

**最值得对照的是 GLFM 的两组结果。** 在 Vaihingen 上，单加 GLFM 时 mIoU 提高 0.39 个百分点，BIoU 却降低 0.28 个百分点。在已有 MSTB 的基础上再加 GLFM，BIoU 从 54.32 升到 55.21。只看区域平均分会漏掉这一区别。若将它迁移到水面漂浮物分割，可以固定编码器和数据划分，按相同顺序做消融，同时观察小目标轮廓与水面反光处的误分。

原文使用 Potsdam 的 RGB 影像及 Vaihingen 的 IR、R、G 影像。训练设置包括 AdamW、初始学习率 $6\times10^{-4}$、权重衰减 0.01、余弦退火、批量 8 和 100 个 epoch。原文推理还结合了多尺度和翻转。当前脚本只验证单次完整前向与导出的计算一致性，无法据此评估训练后的分割精度。
