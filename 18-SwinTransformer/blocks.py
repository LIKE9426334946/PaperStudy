"""Swin Transformer v1 的图块嵌入、窗口注意力、残差块与图块合并。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PatchEmbedding(nn.Module):
    """4×4 不重叠图块的线性投影，输出 [B, H/4, W/4, C]（尺寸向上取整）。"""

    def __init__(self, in_channels: int, dim: int, image_size: tuple[int, int]):
        super().__init__()
        self.image_size = image_size
        self.pad_h, self.pad_w = ((-size) % 4 for size in image_size)
        self.projection = nn.Conv2d(in_channels, dim, kernel_size=4, stride=4)
        self.norm = nn.LayerNorm(dim)

    def forward(self, image: Tensor) -> Tensor:
        if image.shape[-2:] != self.image_size:
            raise ValueError(
                f"模型配置的图像高宽为 {self.image_size}，实际为 {tuple(image.shape[-2:])}"
            )
        if self.pad_h or self.pad_w:
            image = F.pad(image, (0, self.pad_w, 0, self.pad_h))
        x = self.projection(image)               # [B, C, H1, W1]
        return self.norm(x.permute(0, 2, 3, 1))  # 每个 token 在 C 维归一化


def window_partition(x: Tensor, size: int) -> Tensor:
    """[B, H, W, C] → [B*nW, M², C]，H、W 已对齐窗口边长 M。"""
    batch, height, width, channels = x.shape
    x = x.reshape(batch, height // size, size, width // size, size, channels)
    x = x.permute(0, 1, 3, 2, 4, 5)  # 两个窗口编号在前，两个窗内坐标在后
    return x.reshape(-1, size * size, channels)


def window_reverse(windows: Tensor, size: int, height: int, width: int) -> Tensor:
    """还原窗口在二维网格上的位置，是 window_partition 的逆操作。"""
    channels = windows.shape[-1]
    x = windows.reshape(-1, height // size, width // size, size, size, channels)
    x = x.permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, height, width, channels)


def make_window_mask(
    resolution: tuple[int, int], size: int, shift: tuple[int, int]
) -> Tensor | None:
    """返回 [nW, M², M²] 布尔掩码，True 表示禁止注意。只依赖网格几何。"""
    height, width = resolution
    pad_h, pad_w = (-height) % size, (-width) % size
    if shift == (0, 0) and pad_h == 0 and pad_w == 0:
        return None

    rows = torch.arange(height + pad_h)
    cols = torch.arange(width + pad_w)
    # 在原图上给真正的移位窗口编号。即使 roll 后碰到一起，跨边界的编号仍不同。
    row_group = (rows - shift[0]) // size + 1
    col_group = (cols - shift[1]) // size + 1
    groups = row_group[:, None] * ((width + pad_w) // size + 1) + col_group[None, :]
    valid = (rows[:, None] < height) & (cols[None, :] < width)
    groups = groups.masked_fill(~valid, -1)  # 填充 token 只能相互看见，之后会裁去
    groups = torch.roll(groups, shifts=(-shift[0], -shift[1]), dims=(0, 1))
    labels = window_partition(groups[None, :, :, None], size).squeeze(-1)
    return labels[:, :, None] != labels[:, None, :]


class WindowAttention(nn.Module):
    """按公式 (4) 在每个窗口内计算多头注意力，每个头拥有自己的相对位置偏置。"""

    def __init__(self, dim: int, size: int, num_heads: int):
        super().__init__()
        if num_heads < 1 or dim % num_heads != 0:
            raise ValueError("注意力头数须为正数且能整除通道数")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.projection = nn.Linear(dim, dim)

        side = 2 * size - 1
        self.relative_position_bias_table = nn.Parameter(torch.empty(side * side, num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        axis = torch.arange(size)
        coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij")).flatten(1)  # [2, M²]
        offsets = coords[:, :, None] - coords[:, None, :]  # query 坐标减 key 坐标
        index = (offsets[0] + size - 1) * side + (offsets[1] + size - 1)
        self.register_buffer("relative_position_index", index, persistent=False)

    def forward(self, windows: Tensor, mask: Tensor | None) -> Tensor:
        batch_windows, tokens, channels = windows.shape
        qkv = self.qkv(windows).reshape(batch_windows, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # 各为 [B*nW, heads, M², d]
        scores = (q * self.scale) @ k.transpose(-2, -1)

        bias = self.relative_position_bias_table[self.relative_position_index]  # [M², M², heads]
        scores = scores + bias.permute(2, 0, 1).unsqueeze(0)
        if mask is not None:
            # 不同图像和不同注意力头中，相同位置的窗口共用掩码。
            scores = scores.reshape(-1, mask.shape[0], self.num_heads, tokens, tokens)
            scores = scores.masked_fill(mask[None, :, None, :, :], float("-inf"))
            scores = scores.reshape(batch_windows, self.num_heads, tokens, tokens)

        weights = scores.softmax(dim=-1)  # 每个 query 对其可见的 keys 归一化
        attended = weights @ v
        merged_heads = attended.transpose(1, 2).reshape(batch_windows, tokens, channels)
        return self.projection(merged_heads)


class DropPath(nn.Module):
    """训练时按样本随机丢弃一条残差分支。输入为 [B, H, W, C]。"""

    def __init__(self, probability: float):
        super().__init__()
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.probability == 0:
            return x
        keep = 1.0 - self.probability
        mask = x.new_empty((x.shape[0], 1, 1, 1)).bernoulli_(keep)
        return x * mask / keep


class SwinTransformerBlock(nn.Module):
    """公式 (3) 的一个块。shift_size=0 对应 W-MSA，shift_size=M//2 对应 SW-MSA。"""

    def __init__(
        self, dim: int, resolution: tuple[int, int], num_heads: int,
        window_size: int, shift_size: int, drop_path: float,
    ):
        super().__init__()
        self.height, self.width = resolution
        self.window_size = window_size
        self.pad_h = (-self.height) % window_size
        self.pad_w = (-self.width) % window_size
        # 某一轴只剩一个窗口时，该轴无需错开。
        self.shift = tuple(shift_size if length > window_size else 0 for length in resolution)
        mask = make_window_mask(resolution, window_size, self.shift)
        self.register_buffer("attention_mask", mask, persistent=False)

        self.norm1 = nn.LayerNorm(dim)
        self.attention = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.pad_h or self.pad_w:
            x = F.pad(x, (0, 0, 0, self.pad_w, 0, self.pad_h))  # NHWC，仅在右、下补齐
        if self.shift != (0, 0):
            x = torch.roll(x, shifts=(-self.shift[0], -self.shift[1]), dims=(1, 2))
        windows = window_partition(x, self.window_size)
        windows = self.attention(windows, self.attention_mask)
        x = window_reverse(
            windows, self.window_size, self.height + self.pad_h, self.width + self.pad_w
        )
        if self.shift != (0, 0):
            x = torch.roll(x, shifts=self.shift, dims=(1, 2))
        if self.pad_h or self.pad_w:
            x = x[:, :self.height, :self.width, :]
        x = shortcut + self.drop_path(x)                  # 第一个残差相加
        return x + self.drop_path(self.mlp(self.norm2(x)))  # 第二个残差相加


class PatchMerging(nn.Module):
    """拼接 2×2 邻域并从 4C 投影到 2C。默认按上传论文附录表 7 的列示顺序。"""

    def __init__(self, dim: int, resolution: tuple[int, int], norm_before_reduction: bool):
        super().__init__()
        self.pad_h, self.pad_w = (length % 2 for length in resolution)
        reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        if norm_before_reduction:  # 作者公开的 v1 分类代码
            self.merge = nn.Sequential(nn.LayerNorm(4 * dim), reduction)
        else:                      # 附录表 7 列出的顺序是 concat 2×2, 2C-d, LN
            self.merge = nn.Sequential(reduction, nn.LayerNorm(2 * dim))

    def forward(self, x: Tensor) -> Tensor:
        if self.pad_h or self.pad_w:
            x = F.pad(x, (0, 0, 0, self.pad_w, 0, self.pad_h))
        top_left, bottom_left = x[:, 0::2, 0::2], x[:, 1::2, 0::2]
        top_right, bottom_right = x[:, 0::2, 1::2], x[:, 1::2, 1::2]
        neighbors = torch.cat((top_left, bottom_left, top_right, bottom_right), dim=-1)
        return self.merge(neighbors)  # [B, ceil(H/2), ceil(W/2), 2C]
