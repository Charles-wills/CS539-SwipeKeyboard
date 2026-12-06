"""
    The gesture encoder (model.ipynb, cells 7-11; paper Sec. 2.1): dilated TCN, 2x downsampling, the DCT heads and
    the layout-conditioned keyboard head, giving per-frame log-emissions over [blank, key_1 .. key_K].
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.device import DTYPE, X, Y, full_precision
from .features import FeatureProjection, RawFeatures, ShapeAdapter


class GRN(nn.Module):
    """Global response normalization (ConvNeXt V2); the norm is taken in full precision."""
    def __init__(self, channels, epsilon, ord, spatial_dim, channel_dim):
        super().__init__()

        shape = [1] * (2 + len(spatial_dim))
        shape[channel_dim] = -1

        self.shape = tuple(shape)
        self.weight = nn.Parameter(torch.zeros(channels, dtype=DTYPE))
        self.bias = nn.Parameter(torch.zeros(channels, dtype=DTYPE))
        self.epsilon = epsilon
        self.ord = ord
        self.spatial_dim = spatial_dim
        self.channel_dim = channel_dim

    def forward(self, x):
        g_c = torch.linalg.vector_norm(x.to(DTYPE), ord=self.ord, dim=self.spatial_dim, keepdim=True)
        n_c = (g_c / (g_c.mean(dim=self.channel_dim, keepdim=True) + self.epsilon)).to(x.dtype)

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
            6. Dropout
            7. Channel projection
            8. Squeeze-and-Excitation and residual addition
    """
    KERNEL_SIZE = 1
    STRIDE = 1
    CHANNEL_DIM = 1
    SPATIAL_DIM = (2,)
    NORM = 2
    GLU_REDUCTION = 2

    def __init__(self, dilation, channels, kernel_size, expansion_factor, epsilon, se_width, dropout):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd so the time axis keeps its length")

        hidden = channels * expansion_factor // DilatedConvBlock1d.GLU_REDUCTION

        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=kernel_size,
                stride=DilatedConvBlock1d.STRIDE,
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
                channels=hidden,
                epsilon=epsilon,
                ord=DilatedConvBlock1d.NORM,
                spatial_dim=DilatedConvBlock1d.SPATIAL_DIM,
                channel_dim=DilatedConvBlock1d.CHANNEL_DIM
            ),
            nn.Dropout(dropout),
            nn.Conv1d(
                in_channels=hidden,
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
        TCN Encoder: a 1x1 stem lifts the input features to the trunk width,
        then a stack of dilated residual blocks.
    """
    BATCH_DIM = 0
    CHANNEL_DIM = 1
    SPATIAL_DIM = 2

    def __init__(self, feature_channels, channels, dilations, **block_args):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels=feature_channels,
                out_channels=channels,
                kernel_size=DilatedConvBlock1d.KERNEL_SIZE
            ),
            nn.BatchNorm1d(channels)
        )
        self.blocks = nn.Sequential(*[
            DilatedConvBlock1d(dilation=dilation, channels=channels, **block_args)
            for dilation in dilations
        ])

    def forward(self, x):
        return self.blocks(self.stem(x))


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
    """
        [B, T, H] -> intention logit [B, T] (λ_t before the sigmoid) and spectral coefficients c_t [B, T, N²].
        Both projections are zero-initialized (paper, Sec. 2.1), so at step zero z_t = 0 and λ_t = 0.5.
    """
    BATCH_DIM = 0
    CHANNEL_DIM = 2
    SPATIAL_DIM = 1

    def __init__(self, in_features, spatial_resolution):
        super().__init__()

        self.intention_head = nn.Linear(
            in_features=in_features,
            out_features=1,
            bias=True
        )

        self.spatial_head = nn.Linear(
            in_features=in_features,
            out_features=spatial_resolution**2,
            bias=True
        )

        for head in (self.intention_head, self.spatial_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        return self.intention_head(x).squeeze(-1), self.spatial_head(x)


def key_basis(keys, n):
    """
        Equation (1): Φ[k, (u, v)] = cos(π u x_k) cos(π v y_k) for u, v in 0..n-1.
        keys [..., K, 2] in the [0, 1]^2 keyboard frame -> [..., K, n²]
    """
    frequencies = math.pi * torch.arange(n, device=keys.device, dtype=keys.dtype)
    cosines = torch.cos(keys.unsqueeze(-1) * frequencies)  # [..., K, 2, n]

    cosx = cosines[..., X, :].unsqueeze(-1)                # [..., K, n, 1]
    cosy = cosines[..., Y, :].unsqueeze(-2)                # [..., K, 1, n]

    return (cosx * cosy).flatten(start_dim=-2)


class KeyboardHead(nn.Module):
    """
        Equations (2) and (6): spectral coefficients and intention logit -> log-emissions over
        [blank, key_1 .. key_K] for the layout given at call time. Runs in full precision.

        intent [B, T], coefficients [B, T, n²], keys [K, 2] or [B, K, 2], mask [K] or [B, K]
    """
    # Finite rather than -inf: -inf log-probs make CTC's gradient NaN (it computes -inf - -inf)
    MASKED_LOGIT = -1e9

    def __init__(self, spatial_resolution):
        super().__init__()

        self.spatial_resolution = spatial_resolution

    def forward(self, intent, coefficients, keys, mask):
        with full_precision(coefficients):
            intent = intent.to(DTYPE)
            coefficients = coefficients.to(DTYPE)

            basis = key_basis(keys.to(DTYPE), self.spatial_resolution)       # Φ [(B,) K, n²]
            logits = coefficients @ basis.transpose(-1, -2)                  # z_t = c_t Φᵀ [B, T, K]
            logits = logits.masked_fill(~mask.unsqueeze(-2), self.MASKED_LOGIT)  # padded keys

            log_keys = F.logsigmoid(intent).unsqueeze(-1) + F.log_softmax(logits, dim=-1)  # log λ_t + log σ_k(z_t)
            log_blank = F.logsigmoid(-intent).unsqueeze(-1)                                 # log (1 - λ_t)

            return torch.cat([log_blank, log_keys], dim=-1)                  # [B, T, K + 1]


class GestureEncoder(nn.Module):
    """
        x [B, 2, T_IN] raw (x, y) and a layout (keys [K, 2], mask [K])
        -> log-emissions [B, T_OUT, K + 1], class 0 = blank (paper, Table 8)
    """
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.features = FeatureProjection(**config["FeatureProjection"])
        self.backbone = nn.Sequential(
            TCN(**config["TCN"]),
            Downsample(**config["Downsample"]),
            ShapeAdapter(Downsample, DCT)
        )
        self.heads = DCT(**config["DCT"])
        self.keyboard = KeyboardHead(**config["KeyboardHead"])

    def encode(self, x):
        """The layout-free outputs: intention logit [B, T_OUT] and spectral coefficients c_t [B, T_OUT, N²]."""
        return self.heads(self.backbone(self.features(x)))

    def forward(self, x, keys, mask):
        intent, coefficients = self.encode(x)

        return self.keyboard(intent, coefficients, keys, mask)



class RawFeatureEncoder(GestureEncoder):
    """
        Ablation only (not in model.ipynb): GestureEncoder with FeatureProjection replaced by RawFeatures, so the TCN
        sees raw (x, y); config["TCN"]["feature_channels"] must be RawFeatures.OUT_CHANNELS (2).
    """
    def __init__(self, config):
        super().__init__(config)

        self.features = RawFeatures()


def build_encoder(config):
    """The encoder a model config describes; config["features"] = "raw" selects the raw-(x, y) ablation."""
    return RawFeatureEncoder(config) if config.get("features", "sg") == "raw" else GestureEncoder(config)
