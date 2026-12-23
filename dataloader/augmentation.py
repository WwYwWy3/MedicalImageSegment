import os
import sys

import albumentations as A
import numpy as np
import cv2
_AUGMET_MAPPING = {
    'Resize': A.Resize, 
    'RandomRotation': A.Rotate,
    'RandomHorizontalFlip': A.HorizontalFlip,
    'RandomVerticalFlip': A.VerticalFlip,
    'GaussNoise': A.GaussNoise,
    'Normlized': A.Normalize,
    'ToTensorV2': A.ToTensorV2
}
# TODO: 要求是 (H, W, C) uint8 or float32, mask: (H, W) uint8
class augmentation:
    def __init__(self, params: list):
        self.params = params
        augmentations = []
        for augment in params:
            augment_name, augment_params = next(iter(augment.items()))
            augmentations.append(_AUGMET_MAPPING[augment_name](**augment_params))
        self.transform = A.Compose(augmentations, p = 1)
        print(self.transform)

    def apply(self):        
        raise NotImplementedError("apply")

class SegmentAug(augmentation):
    def __init__(self, params: dict):
        super().__init__(params)
        self.task = 'segmentation'

    def apply(self, image: np.ndarray, mask: np.ndarray):
        augmented = self.transform(image = image, mask = mask)
        image_aug, mask_aug = augmented['image'], augmented['mask']
        return image_aug, mask_aug

def yaml2dict(yaml_path: str):
    import yaml
    with open(yaml_path, 'r') as f:
        params = yaml.safe_load(f)
    return params