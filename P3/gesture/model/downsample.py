import torch.nn as nn

class Downsample(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()

        self.downsample = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride
            ),
            nn.BatchNorm1d(out_channels)
        )
        
    def forward(self, x):
        return self.downsample(x)
    