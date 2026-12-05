import torch
import torch.nn as nn
import torch.nn.functional as F

import math

X = 0
Y = 1

def _sg_kernel(start, end, order):
    return torch.linalg.pinv(
        (
            torch.arange(
                start=start,
                end=end
            ).unsqueeze(0) ** 
            torch.arange(order)
        ).T
    )

def _speed(v, channel_dim):
    return torch.linalg.norm(v, ord=2, dim=channel_dim)

class SavitskyGolayAlignEdges1D(nn.Module):
    def __init__(self, window, order):
        super().__init__()

        self.cut = window * 2+1

        self.register_buffer(
            "left", 
            torch.stack([_sg_kernel(-w, self.cut-w, order) for w in range(window)], dim=0)
        )
        self.register_buffer(
            "right", 
            torch.stack([_sg_kernel(w-self.cut+1, w+1, order) for w in reversed(range(window))],dim=0)
        )

    def forward(self, y):
        return (
            torch.einsum("wox,bcx -> bcwo", self.left, y[..., :self.cut]),
            torch.einsum("wox,bcx -> bcwo", self.right, y[..., -self.cut:])
        )

class SavitskyGolayConv1D(nn.Module):
    def __init__(self, window, order, edges):
        super().__init__()

        self.edges = edges(window, order)

        self.register_buffer("kernel", _sg_kernel(-window, window+1, order))
        self.register_buffer("orders", torch.tensor([math.factorial(o) for o in range(self.order)]))

    def forward(self, y):
        c, order = y.shape[1], self.orders.numel()
        left, right = self.edges(y)

        kernel = self.kernel.unsqueeze(0).expand(c, -1, -1).reshape(c * order, 1, -1)
        interior = F.conv1D(y, kernel, groups=c).reshape(y.shape[0], c, order, -1).transpose(-1,-2)
        
        beta = torch.cat([left, interior, right], dim=-2)

        return beta * self.orders

class Curvature(nn.Module):
    BATCH_DIM = 0
    CHANNEL_DIM = 2
    SPATIAL_DIM = 1

    def __init__(self, sg, clamp):
        super().__init__()

        self.sg = sg
        self.clamp = clamp

    def curvature(self, v):
        return self.sg(
            torch.atan2(
                v[..., Y],
                v[..., X]
            ).squeeze(1)
        )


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

    def __init__(self, dilation, channels, kernel_size, stride, expansion_factor, epsilon, se_width, feature_channels=None):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels= feature_channels or channels,
                out_channels=channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=dilation * (kernel_size - 1) // 2,
                dilation=dilation,
                groups=channels
            ),
            nn.BatchNorm1d(channels),
            nn.Conv1d(
                in_channels=channels,
                out_channels=channels * expansion_factor,
                kernel_size=DilatedConvBlock1d.KERNEL_SIZE,
                stride=DilatedConvBlock1d.STRIDE
            ),
            nn.GLU(dim=DilatedConvBlock1d.CHANNEL_DIM),
            GRN(
                channels=channels * expansion_factor // DilatedConvBlock1d.GLU_REDUCTION,
                epsilon=epsilon, 
                ord=DilatedConvBlock1d.NORM,
                spatial_dim=DilatedConvBlock1d.SPATIAL_DIM,
                channel_dim=DilatedConvBlock1d.CHANNEL_DIM
            ),
            nn.Conv1d(
                in_channels=channels * expansion_factor // DilatedConvBlock1d.GLU_REDUCTION,
                out_channels=channels,
                kernel_size=DilatedConvBlock1d.KERNEL_SIZE,
                stride=DilatedConvBlock1d.STRIDE
            ),
            SE(
                spatial_dim=DilatedConvBlock1d.SPATIAL_DIM,
                features=channels, 
                w=se_width
            )
        )

    def forward(self, x):
        return x + self.block(x)

class TCN(nn.Module):
    """
        TCN Encocder
    """
    BATCH_DIM = 0
    CHANNEL_DIM = 1
    SPATIAL_DIM = 2
    
    def __init__(self, dilations, feature_channels, **block_args):
        super().__init__()
        first_block = [DilatedConvBlock1d(dilation=dilations[0], feature_channels=feature_channels, **block_args)]
        blocks =  first_block + [DilatedConvBlock1d(dilation=dilation, **block_args) for dilation in dilations[1:]]

        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)

class Downsample(nn.Module):
    BATCH_DIM = 0
    CHANNEL_DIM = 1
    SPATIAL_DIM = 2
    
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

class DCT(nn.Module):
    BATCH_DIM = 0
    CHANNEL_DIM = 2
    SPATIAL_DIM = 1

    def __init__(self, in_features, spatial_resolution):
        super().__init__()

        self.intention_head = nn.Sequential(
            nn.Linear(
                in_features=in_features, 
                out_features=1,
                bias=True
            ),
            nn.Sigmoid()
        )
        self.spatial_head = nn.Linear(
            in_features=in_features, 
            out_features=spatial_resolution**2,
            bias=True
        )
        

    def forward(self, x):
        return self.intention_head(x), self.spatial_head(x)

class ShapeAdapter(nn.Module):
    def __init__(self, from_class, to_class):
        super().__init__()

        dim = [-1, -1, -1]
        dim[to_class.BATCH_DIM] = from_class.BATCH_DIM
        dim[to_class.CHANNEL_DIM] = from_class.CHANNEL_DIM
        dim[to_class.SPATIAL_DIM] = from_class.SPATIAL_DIM

        self.dims = tuple(dim)

    def forward(self, x):
        return x.permute(*self.dims)

class GestureModel(nn.Module):
    def __init__ (self, config):
        super().__init__()

        self.model = nn.Sequential(
            TCN(**config["TCN"]),
            Downsample(**config["Downsample"]),
            ShapeAdapter(Downsample, DCT),
            DCT(**config["DCT"])
        )

    def forward(self, x):
        return self.model(x)

