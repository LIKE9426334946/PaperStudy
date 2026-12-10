"""Broden+ 的物体—部件标签关系，以及论文中与标注方式有关的损失。"""

from torch import Tensor
from torch.nn import functional as F


# 取自作者发布的 object_part_hierarchy.csv，保留原行序和组内顺序。
# 键为物体 ID。值从局部 ID 0（部件背景）开始，依次列出全局部件 ID。
PARTS_BY_OBJECT = {
    2: (0, 82),  # sky
    5: (0, 5, 8, 24, 35, 40, 53, 59, 60, 61, 84, 88, 92, 93, 96, 97, 107, 113, 114, 122, 129, 134, 142, 147),  # building
    6: (0, 1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 20),  # person
    7: (0, 110),  # ceiling
    8: (0, 1, 8, 21, 28, 31, 52, 58, 64, 74, 112),  # table
    9: (0, 59, 87, 94, 100, 103, 118, 120, 133, 135),  # window
    10: (0, 66),  # road
    12: (0, 1, 4, 20, 32, 33, 38, 43, 52, 64, 85),  # chair
    13: (0, 5, 8, 12, 19, 26, 30, 35, 37, 39, 62, 117, 146),  # car
    15: (0, 46),  # painting
    16: (0, 5, 41, 47, 59, 70, 127, 144),  # door
    18: (0, 22, 75, 78, 79, 102),  # light
    19: (0, 1, 8, 21, 31, 58, 64, 69, 74),  # cabinet
    21: (0, 4, 22, 24, 28, 75, 80, 89, 99, 104),  # lamp
    28: (0, 1, 27, 28, 48, 58, 105, 148, 151),  # bed
    29: (0, 1, 4, 20, 32, 33, 38, 43, 52, 64),  # sofa
    32: (0, 8, 31, 58),  # shelf
    33: (0, 25, 44),  # bottle
    39: (0, 46),  # mirror
    42: (0, 29, 77, 95, 112),  # sink
    43: (0, 1, 2, 3, 6, 7, 9, 10, 17, 18, 23),  # dog
    44: (0, 1, 4, 20, 32, 33, 38, 43, 52, 64, 126),  # armchair
    46: (0, 149),  # wall socket
    47: (0, 4, 22, 78),  # sconce
    48: (0, 27),  # pillow
    49: (0, 1, 2, 3, 6, 7, 9, 10, 17, 23),  # cat
    54: (0, 83),  # clock
    56: (0, 28, 137, 139),  # column
    57: (0, 12, 49, 55, 56),  # bicycle
    59: (0, 1, 31, 52, 69),  # coffee table
    61: (0, 22),  # spotlight
    67: (0, 1, 21, 31),  # desk
    68: (0, 12, 17, 25, 34, 45, 54, 125, 130, 132),  # airplane
    69: (0, 1, 2, 3, 6, 10, 15, 17, 34, 42),  # bird
    70: (0, 5, 8, 24, 35, 40, 60, 61, 114),  # house
    74: (0, 36),  # television
    75: (0, 4, 22, 75, 89, 99),  # chandelier
    77: (0, 50, 51),  # pottedplant
    80: (0, 97),  # stairway
    81: (0, 5, 8, 12, 19, 30, 37, 39),  # van
    82: (0, 21, 65, 72, 115, 136),  # stove
    83: (0, 12, 39),  # truck
    85: (0, 21, 31, 58, 64, 74),  # chest of drawers
    87: (0, 20, 33),  # seat
    89: (0, 28, 77, 116, 140),  # glass
    91: (0, 28, 109),  # telephone
    95: (0, 36),  # monitor
    98: (0, 1, 32),  # stool
    104: (0, 75, 90, 121),  # fan
    105: (0, 1, 2, 3, 6, 7, 10, 17, 18, 73),  # horse
    106: (0, 12, 19, 49),  # motorbike
    108: (0, 2, 19, 63, 119, 141),  # train
    109: (0, 29, 95),  # bathtub
    110: (0, 57, 76, 77),  # toilet
    111: (0, 8),  # refrigerator
    113: (0, 8, 21),  # wardrobe
    117: (0, 67, 71, 81, 86, 128),  # computer
    120: (0, 5, 8, 12, 19, 26, 30, 35),  # bus
    122: (0, 8, 36, 65, 111),  # microwave
    127: (0, 4, 20, 28, 32, 131),  # swivel chair
    131: (0, 1, 33, 43),  # ottoman
    141: (0, 1, 2, 3, 6, 7, 10, 17, 18, 91),  # sheep
    142: (0, 1, 2, 3, 6, 7, 10, 17, 18, 91),  # cow
    143: (0, 69),  # bookcase
    145: (0, 25, 124),  # exhaust hood
    153: (0, 5, 12, 39),  # coach
    154: (0, 8, 65),  # dishwasher
    160: (0, 8, 65),  # oven
    161: (0, 36),  # monitoring device
    170: (0, 1, 28, 98, 101, 103, 108, 138),  # pool table
    180: (0, 47),  # mug
    184: (0, 47),  # pitcher
    204: (0, 8, 21),  # kitchen island
    213: (0, 8, 21),  # buffet
    214: (0, 47),  # kettle
    240: (0, 8),  # washer
    321: (0, 5),  # lighthouse
}
NUM_PART_CHANNELS = sum(len(parts) for parts in PARTS_BY_OBJECT.values())


def masked_cross_entropy(logits: Tensor, target: Tensor, ignore_index: int = 0) -> Tensor:
    """以有效像素数为分母。物体、材质的标签 0 为未标注。"""
    total = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="sum")
    return total / (target != ignore_index).sum().clamp_min(1)


def part_loss(
    logits: Tensor,
    object_ids: Tensor,
    local_part_ids: Tensor,
    annotated_groups: Tensor,
) -> Tensor:
    """同分辨率的 logits [B,427,h,w]、两张标签图 [B,h,w]、标注标志 [B,77]。

    local_part_ids 给出所属物体组内的类号，0 是有效背景，-1 是未标注。
    annotated_groups 是布尔矩阵，第 g 列表示该图像是否为第 g 个物体组提供部件标注。
    """
    group_widths = [len(parts) for parts in PARTS_BY_OBJECT.values()]
    group_logits = logits.split(group_widths, dim=1)
    loss = logits.new_zeros(())
    for group, (object_id, scores) in enumerate(zip(PARTS_BY_OBJECT, group_logits)):
        supervised = (object_ids == object_id) & annotated_groups[:, group, None, None]
        target = local_part_ids.masked_fill(~supervised, -1)
        loss = loss + masked_cross_entropy(scores, target, ignore_index=-1)
    return loss


def texture_loss(logits: Tensor, image_labels: Tensor) -> Tensor:
    """将每张纹理小图的图像级标签广播到它的预测网格，再求逐位置交叉熵。"""
    target = image_labels[:, None, None].expand(-1, logits.shape[-2], logits.shape[-1])
    return F.cross_entropy(logits, target)
