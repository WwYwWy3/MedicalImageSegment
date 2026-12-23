import os
import sys
import warnings
from typing import Dict

from ..AttUNet import attentionunet
from ..CDFormer import cdformer
from ..MobileUViT import mobileuvit, mobileuvit_l
from ..ResUKAN import resukan
from ..SwinUNet import swinunet
from ..TransAttUNet import transattunet
from ..UKAN import ukan
from ..UNeXt import unext
from ..UNet import unet
from ..WCENet import wcenet # 2026
from ..FBAMPSM.models import fbampsm # 2026
from ..FreqConvMamba import freqconvmamba # 2026
warnings.filterwarnings("ignore")

def create_baseline_segmentation(model_name, params: Dict):
    if model_name == 'unet':
        return unet(**params)
    elif model_name == 'attentionunet':
        return attentionunet(**params)
    elif model_name == 'cdformer':
        return cdformer(**params)
    elif model_name == 'mobileuvit':
        return mobileuvit(**params)
    elif model_name == 'mobileuvit_l':
        return mobileuvit_l(**params)
    elif model_name == 'resukan':
        return resukan(**params)
    elif model_name == 'swinunet':
        return swinunet(**params)
    elif model_name == 'transattunet':
        return transattunet(**params)
    elif model_name == 'ukan':
        return ukan(**params)
    elif model_name == 'unext':
        return unext(**params)
    elif model_name == 'wcenet':
        return wcenet(**params)
    elif model_name == 'fbampsm':
        return fbampsm(**params)
    elif model_name == 'freqconvmamba':
        return freqconvmamba(**params)
    else:
        raise ValueError(f'Unknown model name: {model_name}')

