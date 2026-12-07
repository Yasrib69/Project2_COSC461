import torch.nn as nn
from torchvision.models.video import (
    r2plus1d_18,
    R2Plus1D_18_Weights
)


def build_model(pretrained=True):

    weights = (
        R2Plus1D_18_Weights.DEFAULT
        if pretrained else None
    )

    model = r2plus1d_18(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features, 1
    )

    return model
