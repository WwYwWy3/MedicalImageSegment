# coding=utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import os

import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url # 导入 load_state_dict_from_url 函数
from .swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys

logger = logging.getLogger(__name__)

class SwinUnet(nn.Module):
    def __init__(self, img_size=224, num_classes=1, zero_head=False,input_channel=3, vis=False):
        super(SwinUnet, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.swin_unet = SwinTransformerSys(img_size=224,
                                patch_size=4,
                                in_chans=3,
                                num_classes=num_classes,
                                embed_dim=96,
                                depths=[2, 2, 6, 2],
                                num_heads=[3, 6, 12, 24],
                                window_size=7,
                                mlp_ratio=4.,
                                qkv_bias=True,
                                qk_scale=None,
                                drop_rate=0.0,
                                drop_path_rate=0.1,
                                ape=False,
                                patch_norm=True,
                                use_checkpoint=True)

    def forward(self, x):

        logits = self.swin_unet(x)
        return logits

    def load_from(self, pretrained_path: str = None):
        """加载预训练权重；pretrained_path 可以是本地 .pth，也可以是 URL，默认用 ImageNet 的 swin_tiny。"""
        pretrained_path = pretrained_path or "https://huggingface.co/FengheTan9/U-Stone/resolve/main/swin_tiny_patch4_window7_224.pth"
        print("pretrained_path:{}".format(pretrained_path))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if os.path.isfile(pretrained_path):  # 本地权重文件
            pretrained_dict = torch.load(pretrained_path, map_location=device, weights_only=True)
        elif pretrained_path.startswith(('http://', 'https://')):
            pretrained_dict = load_state_dict_from_url(pretrained_path, progress=True, weights_only=True)
        else:
            raise FileNotFoundError(f'预训练权重不存在: {pretrained_path}')

        if "model_state_dict" in pretrained_dict:  # 本项目的训练 checkpoint
            pretrained_dict = pretrained_dict["model_state_dict"]

        if "model" not in pretrained_dict:
            print("---start load pretrained modle by splitting---")
            # 去掉 module. / swin_unet. 前缀后按同名键加载
            pretrained_dict = {k.replace("module.swin_unet.", "").replace("swin_unet.", ""): v
                               for k, v in pretrained_dict.items()}
            for k in list(pretrained_dict.keys()):
                if "output" in k:
                    print("delete key:{}".format(k))
                    del pretrained_dict[k]
            self.swin_unet.load_state_dict(pretrained_dict, strict=False)
            return
        pretrained_dict = pretrained_dict['model']
        print("---start load pretrained modle of swin encoder---")

        model_dict = self.swin_unet.state_dict()
        full_dict = copy.deepcopy(pretrained_dict)
        for k, v in pretrained_dict.items():
            if "layers." in k:
                current_layer_num = 3-int(k[7:8])
                current_k = "layers_up." + str(current_layer_num) + k[8:]
                full_dict.update({current_k:v})
        for k in list(full_dict.keys()):
            if k in model_dict:
                if full_dict[k].shape != model_dict[k].shape:
                    print("delete:{};shape pretrain:{};shape model:{}".format(k,v.shape,model_dict[k].shape))
                    del full_dict[k]

        self.swin_unet.load_state_dict(full_dict, strict=False)
 