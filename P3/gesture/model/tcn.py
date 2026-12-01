import torch
import torch.nn as nn

class GRN(nn.Module):

    def __init__(self, channels, epsilon, ord, spatial_dim, channel_dim):
        super().__init__()
    
        shape = [1] * (2 + len(spatial_dim))
        shape[channel_dim] = -1

        self.shape = tuple(shape)
        self.weight = nn.Parameter(torch.zeros(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.epsilon = epsilon
        self.ord = ord
        self.spatial_dim = spatial_dim
        self.channel_dim = channel_dim
        
    def forward(self, x):
        g_c = torch.linalg.norm(x, ord=self.ord, dim=self.spatial_dim, keepdim=True)
        n_c = g_c / (g_c.mean(dim=self.channel_dim, keepdim=True) + self.epsilon)

        return x + torch.addcmul(self.bias.view(self.shape), self.weight.view(self.shape), x * n_c)

class SE(nn.Module):
    def __init__(self, spatial_dim, features, w):
        super().__init__()

        self.spatial_dim = spatial_dim
        self.net = nn.Sequential(
            nn.Linear(in_features=features, out_features=w),
            nn.ReLU(),
            nn.Linear(in_features=w, out_features=features),
            nn.Sigmoid()
        )

    def forward(self, x):
        s = x.mean(dim=self.spatial_dim)
        q = self.net(s).unsqueeze(-1)

        return q * x

class DilatedConvBlock1d(nn.Module):
    """
        TCN Encoder Block performing:
            1. Dilated Depthwise Convolution
            2. Batch Normalization
            3. Channel Expansion
            4. Gated Linear Unit
            5. Global Response Normalization
            6. Channel projection
            7. Squeeze-and-Excitation and residual addition
    """
    KERNEL_SIZE = 1
    STRIDE = 1
    CHANNEL_DIM = 1
    SPATIAL_DIM = (2,)
    NORM = 2
    GLU_REDUCTION = 2

    def __init__(self, dilation, channels, kernel_size, stride, expansion_factor, epsilon, se_width):
        super().__init__()

        padding = dilation * (kernel_size - 1) // 2
        expanded_channels = channels * expansion_factor
        glu_channels = channels * expansion_factor // DilatedConvBlock1d.GLU_REDUCTION

        self.dilated_conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=channels
        )
        self.batch_norm = nn.BatchNorm1d(channels)
        self.channel_expansion = nn.Conv1d(
            in_channels=channels,
            out_channels=expanded_channels,
            kernel_size=DilatedConvBlock1d.KERNEL_SIZE,
            stride=DilatedConvBlock1d.STRIDE
        )
        self.glu = nn.GLU(dim=DilatedConvBlock1d.CHANNEL_DIM)
        self.grn = GRN(
            channels=glu_channels,
            epsilon=epsilon, 
            ord=DilatedConvBlock1d.NORM,
            spatial_dim=DilatedConvBlock1d.SPATIAL_DIM,
            channel_dim=DilatedConvBlock1d.CHANNEL_DIM
        )
        self.channel_projection = nn.Conv1d(
            in_channels=glu_channels,
            out_channels=channels,
            kernel_size=DilatedConvBlock1d.KERNEL_SIZE,
            stride=DilatedConvBlock1d.STRIDE
        )
        self.se = SE(
            spatial_dim=DilatedConvBlock1d.SPATIAL_DIM,
            features=channels, 
            w=se_width
        )
        self.block = nn.Sequential(
            self.dilated_conv,
            self.batch_norm,
            self.channel_expansion,
            self.glu,
            self.grn,
            self.channel_projection,
            self.se
        )

    def forward(self, x):
        return x + self.block(x)

class TCN(nn.Module):
    """
        TCN Encocder
    """
    def __init__(self, dilations, **block_args):
        super().__init__()
        blocks = [DilatedConvBlock1d(dilation=dilation, **block_args) for dilation in dilations]

        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)