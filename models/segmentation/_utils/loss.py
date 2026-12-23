import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.losses import DiceLoss
import numpy as np
from typing import Dict, List, Optional, Any

def transform_multi_to_onehot(gt: torch.Tensor, class_nums: int, have_channel: bool = False):
    # gt: [batch, 1, ...] or [batch, ...]，2D / 3D 
    if have_channel:
        gt_ = gt.squeeze(1).to(torch.long)
    else:
        gt_ = gt.to(torch.long)
    gt_onehot = F.one_hot(gt_, num_classes = class_nums).movedim(-1, 1).float() # [batch, class_nums, ...]
    return gt_onehot

class LossFunction_segmentation(nn.Module):
    def __init__(self, w_dice: float = 0.5, w_ce: float = 1, class_nums: int = 14, gt_have_channel: bool = False) -> None:
        super().__init__()
        self.w_dice = w_dice
        self.w_ce = w_ce
        self.class_nums = class_nums
        self.gt_have_ch = gt_have_channel
        # class_nums == 1 走二分类（sigmoid + BCE），否则多分类（softmax + CE）
        # softmax/sigmoid=True 表示 pred 直接传 logits
        if class_nums == 1:
            self.dice_loss = DiceLoss(include_background=True, sigmoid=True, reduction="mean")
        else:
            self.dice_loss = DiceLoss(include_background=False, softmax=True, reduction="mean")

    def forward(self, pred, gt):
        # pred: [batch, class, ...] logits; gt: [batch, ...] 或 [batch, 1, ...] 标签图
        target = gt.squeeze(1) if self.gt_have_ch else gt
        if self.class_nums == 1:
            dice = self.dice_loss(pred, target.float().unsqueeze(1))
            ce = F.binary_cross_entropy_with_logits(pred.squeeze(1), target.float())
        else:
            dice = self.dice_loss(pred, transform_multi_to_onehot(target, self.class_nums))
            ce = F.cross_entropy(pred, target.long())
        return self.w_dice * dice + self.w_ce * ce
