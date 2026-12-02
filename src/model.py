import torch
import torch.nn as nn

from torchvision.models.video import (
    r2plus1d_18,
    R2Plus1D_18_Weights
)


class EFRegressionModel(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        # Select pretrained or randomly initialized weights
        weights = (
            R2Plus1D_18_Weights.DEFAULT
            if pretrained else None
        )

        self.model = r2plus1d_18(weights=weights)

        # Replace classification layer with regression layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, 1)

        # Apply the same normalization to both experiments
        self.register_buffer(
            "mean",
            torch.tensor(
                [0.43216, 0.394666, 0.37645]
            ).view(1, 3, 1, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.22803, 0.22145, 0.216989]
            ).view(1, 3, 1, 1, 1)
        )

    def forward(self, x):

        x = (x - self.mean) / self.std

        prediction = self.model(x)

        return prediction.squeeze(-1)


# Test the model using synthetic input
if __name__ == "__main__":

    model = EFRegressionModel(pretrained=False)
    model.eval()

    video = torch.rand(1, 3, 16, 112, 112)

    with torch.no_grad():
        prediction = model(video)

    print("Input shape:", video.shape)
    print("Output shape:", prediction.shape)
    print("Predicted EF:", prediction)
