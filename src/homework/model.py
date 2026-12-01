import torch
from torch import nn


class WineClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, bottleneck_size, dropout, num_classes):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(input_size))
        self.register_buffer("feature_scale", torch.ones(input_size))
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.Linear(bottleneck_size, num_classes),
        )

    def fit_normalization(self, features):
        self.feature_mean.copy_(features.mean(dim=0))
        scale = features.std(dim=0, correction=0)
        self.feature_scale.copy_(torch.where(scale > 0, scale, 1.0))

    def forward(self, features):
        return self.layers((features - self.feature_mean) / self.feature_scale)


def to_tensors(data, feature_columns):
    features = torch.from_numpy(data[feature_columns].to_numpy(dtype="float32", copy=True))
    targets = torch.from_numpy(data["target"].to_numpy(dtype="int64", copy=True))
    return features, targets
