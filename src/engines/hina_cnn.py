import torch
import torch.nn as nn


def initialize_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        # Paper seems to have used Xavier uniform initialization
        nn.init.xavier_uniform_(m.weight)

        # Biases are initialized to zero
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()

        # CBAM suggests kernel_size=7 for large receptive fields
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # (1) MaxPool and AvgPool along the channel dimension
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # (2) Concatenate and Convolve
        res = torch.cat([avg_out, max_out], dim=1)
        res = self.conv(res)

        # (3) Broadcast the spatial mask back to the original input
        return x * self.sigmoid(res)


class HINACNN(nn.Module):
    def __init__(self):
        super().__init__()

        # We define the backbone CNN directly based on Table II of this paper:
        # https://ieeexplore.ieee.org/document/11078027
        # This is a more modern approach vs. the original SigNet

        self.features = nn.Sequential(
            # ------------------------------------------------------------------
            # (1) Convolution + Leaky ReLU + Pooling
            nn.Conv2d(
                in_channels=1, out_channels=32, kernel_size=7, stride=1, padding=3
            ),
            nn.LeakyReLU(negative_slope=0.3),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # ------------------------------------------------------------------
            # (2) Convolution + Batch norm. + Leaky ReLU + Pooling
            nn.Conv2d(
                in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2
            ),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.3),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # ------------------------------------------------------------------
            # (3) Convolution + Batch norm. + Leaky ReLU + Pooling
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=1,
            ),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.3),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # ------------------------------------------------------------------
            # (4) Convolution + Leaky ReLU + Dropout
            nn.Conv2d(
                in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1
            ),
            nn.LeakyReLU(negative_slope=0.3),
            nn.Dropout(p=0.3),  # Rate: 0.2
            # ------------------------------------------------------------------
            # (5) Convolution + Leaky ReLU + Pooling + Dropout
            nn.Conv2d(
                in_channels=256, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            nn.LeakyReLU(negative_slope=0.3),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # ------------------------------------------------------------------
            # (5.5) Spatial attention
            ChannelAttention(in_planes=512),
            SpatialAttention(kernel_size=7),
            # ------------------------------------------------------------------
            # (6) Global avg. pooling
            nn.Dropout(p=0.3),  # Rate: 0.2
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        self.classifier = nn.Sequential(
            # ------------------------------------------------------------------
            # (7) Dense
            nn.Dropout(p=0.5),  # Current best has this at 0.5
            nn.Linear(in_features=512, out_features=512),
            # ------------------------------------------------------------------
            # (8) Dense
            nn.Dropout(p=0.5),  # Current best has this at 0.5
            nn.Linear(in_features=512, out_features=128),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
