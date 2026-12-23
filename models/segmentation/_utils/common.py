import torch
def to_three_channels(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 1:
        return x.repeat(1, 3, *([1] * (x.dim() - 2)))
    return x
