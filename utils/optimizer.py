import torch.nn as nn

import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

def create_optimizer(name: str, params: dict):
    """
        params:{
            params: model.parameters()
            other params
        }
    """
    if name == "adam":
        return optim.Adam(**params)
    elif name == "adamw":
        return optim.AdamW(**params)
    elif name == 'sgd':
        return optim.SGD(**params)
    else:
        raise ValueError(f"Optimizer {name} is not supported")

def create_lr_scheduler(optimizer: optim.Optimizer, name: str, params: dict):
    if name == 'steplr':
        return lr_scheduler.StepLR(optimizer, **params)
    elif name == 'cosineannealinglr':
        return lr_scheduler.CosineAnnealingLR(optimizer, **params)
    elif name == 'cosineannealingwarmrestarts':
        return lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **params)
    else:
        raise ValueError(f"LR Scheduler {name} is not supported")