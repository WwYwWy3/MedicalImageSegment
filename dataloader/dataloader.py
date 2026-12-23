import os
import sys
from torch.utils.data import DataLoader

from .segmentation import BraTS2021_Dataset, BTCV_Dataset
from typing import Union
from .augmentation import SegmentAug
DATASET_MAPPING = {
    'segmentation':{
        'BraTS2021': BraTS2021_Dataset,
        'BTCV': BTCV_Dataset
    },
}

AUGMENT_MAPPING = {
    'segmentation': SegmentAug
}

def create_dataloader(
    task: str, 
    dataset_name: str,
    data_format: str, # 3D or 2D
    image_root: str,
    mode: str,
    splits: list,
    augment_config: dict,
    batch_size: int = 16,
    num_workers: int = 4
):
    task_ = task.lower()
    if dataset_name not in DATASET_MAPPING[task_].keys():
        raise ValueError(f'Unknown dataset name: {dataset_name}')
        
    augment = AUGMENT_MAPPING[task_](augment_config)    
    dataset = DATASET_MAPPING[task_][dataset_name](image_root, mode, splits, augment)

    if data_format == '3D' and (mode == 'validation' or mode == 'test'): # 3D数据集需要按照 case 测评，一个case包含多个切片
        shuffle = False
    else:
        shuffle = True
    return DataLoader(dataset, batch_size = batch_size, shuffle = shuffle, num_workers = num_workers), dataset