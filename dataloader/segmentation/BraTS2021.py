import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

class BraTS2021_Dataset(Dataset):
    def __init__(self, image_root, mode, splits, augment):
        super().__init__()
        self.data_list = self._load_dataset(os.path.join(image_root, mode), splits)
        if mode == 'train':
            random.shuffle(self.data_list)
        self.augment = augment

    def _load_dataset(self, image_root, cases):
        data_list = []
        for case_id, case in enumerate(cases):
            case_root = os.path.join(image_root, case)
            image_list = os.listdir(os.path.join(case_root, 'image'))
            mask_list = os.listdir(os.path.join(case_root, 'mask'))
            for image, mask in zip(image_list, mask_list):
                data_list.append({
                    'root': case_root,
                    'image': image,
                    'mask': mask,
                    'case_id': case_id
                })
        return data_list

    def _load_image(self, image_path, dtype) -> np.ndarray:
        data: np.ndarray = np.load(image_path)
        return data.astype(dtype)

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, index):
        data = self.data_list[index]
        data_root, image, mask, case_id = data['root'], data['image'], data['mask'], data['case_id']
        image = self._load_image(os.path.join(data_root, 'image', image), np.float32)
        mask = self._load_image(os.path.join(data_root, 'mask', mask), np.uint8)
        image_aug, mask_aug = self.augment.apply(image, mask)
        
        if image_aug.shape[0] == 1:
            image_aug = image_aug.repeat(3, 1, 1)

        return {'image': image_aug, 'mask': mask_aug, 'case_id': case_id}

def yaml2dict(yaml_path: str):
    import yaml
    with open(yaml_path, 'r') as f:
        params = yaml.safe_load(f)
    return params