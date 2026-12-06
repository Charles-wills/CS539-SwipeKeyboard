"""
    Per-timestep input features (model.ipynb, cells 5 and 6; paper Sec. 2.1): Savitzky-Golay smoothing and
    derivatives, curvature, and the [B, 8, T] FeatureProjection. RawFeatures is new, for the raw-(x, y) ablation.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.device import DTYPE, X, Y, full_precision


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


def sg_kernel(start, end, degree):
    """
        Savitzky-Golay least-squares fit over the sample offsets [start, end):
        row d maps the window to the coefficient of the degree-d term.
    """
    offsets = torch.arange(start, end, dtype=torch.float64)
    vandermonde = offsets.unsqueeze(-1) ** torch.arange(degree + 1, dtype=torch.float64)  # [window, degree + 1]

    return torch.linalg.pinv(vandermonde).to(DTYPE)  # [degree + 1, window]


class SavitskyGolayAlignEdges1D(nn.Module):
    """Fits the first and last `window` samples with off-centre windows so the output keeps the input length."""
    def __init__(self, window, degree):
        super().__init__()

        self.cut = window * 2 + 1

        self.register_buffer(
            "left",
            torch.stack([sg_kernel(-w, self.cut - w, degree) for w in range(window)], dim=0)
        )
        self.register_buffer(
            "right",
            torch.stack([sg_kernel(w - self.cut + 1, w + 1, degree) for w in reversed(range(window))], dim=0)
        )

    def forward(self, y):
        return (
            torch.einsum("wox,bcx -> bcwo", self.left, y[..., :self.cut]),
            torch.einsum("wox,bcx -> bcwo", self.right, y[..., -self.cut:])
        )


class SavitskyGolayConv1D(nn.Module):
    """[B, C, T] -> [B, C, T, degree + 1]: the smoothed signal and its per-sample derivatives."""
    BATCH_DIM = 0
    CHANNEL_DIM = 1
    SPATIAL_DIM = 2

    def __init__(self, window, degree, edges=SavitskyGolayAlignEdges1D):
        super().__init__()

        self.edges = edges(window, degree)

        self.register_buffer("kernel", sg_kernel(-window, window + 1, degree))
        self.register_buffer(
            "factorials",
            torch.tensor([math.factorial(d) for d in range(degree + 1)], dtype=DTYPE)
        )

    def forward(self, y):
        b, c, _ = y.shape
        order = self.factorials.numel()
        left, right = self.edges(y)

        kernel = self.kernel.unsqueeze(0).expand(c, -1, -1).reshape(c * order, 1, -1)
        interior = F.conv1d(y, kernel, groups=c).reshape(b, c, order, -1).transpose(-1, -2)

        coefficients = torch.cat([left, interior, right], dim=-2)

        # the degree-d coefficient times d! is the d-th derivative
        return coefficients * self.factorials


def unwrap(phase, dim=-1):
    """torch version of numpy.unwrap: removes 2π jumps along dim."""
    delta = torch.diff(phase, dim=dim)
    wrapped = torch.remainder(delta + math.pi, 2 * math.pi) - math.pi
    wrapped = torch.where((wrapped == -math.pi) & (delta > 0), math.pi, wrapped)
    correction = torch.where(delta.abs() < math.pi, torch.zeros_like(delta), wrapped - delta)

    return torch.cat([
        phase.narrow(dim, 0, 1),
        phase.narrow(dim, 1, phase.size(dim) - 1) + correction.cumsum(dim=dim)
    ], dim=dim)


class Curvature(nn.Module):
    """[B, 2, T] velocity -> [B, 1, T]: rate of change of the heading atan2(ẏ, ẋ), clamped to [-clamp, clamp]."""
    DERIVATIVE = 1

    def __init__(self, sg, clamp):
        super().__init__()

        self.sg = sg
        self.clamp = clamp

    def forward(self, velocity):
        heading = unwrap(torch.atan2(velocity[:, Y], velocity[:, X]), dim=-1)  # [B, T]

        return self.sg(heading.unsqueeze(1))[..., self.DERIVATIVE].clamp(-self.clamp, self.clamp)


class FeatureProjection(nn.Module):
    """
        [B, 2, T] raw (x, y) -> [B, 8, T] per-timestep features (paper, Sec. 2.1):
        x, y, ẋ, ẏ, ẍ, ÿ, speed, curvature. Always computed in full precision.
    """
    BATCH_DIM = 0
    CHANNEL_DIM = 1
    SPATIAL_DIM = 2
    OUT_CHANNELS = 8

    POSITION = 0
    VELOCITY = 1
    ACCELERATION = 2

    def __init__(self, window, degree, clamp):
        super().__init__()

        if degree < self.ACCELERATION:
            raise ValueError("degree must be at least 2 to give acceleration")

        self.sg = SavitskyGolayConv1D(window, degree)
        self.curvature = Curvature(self.sg, clamp)

    def forward(self, x):
        with full_precision(x):
            derivatives = self.sg(x.to(DTYPE))[..., :self.ACCELERATION + 1]  # [B, 2, T, 3]

            velocity = derivatives[..., self.VELOCITY]                       # [B, 2, T]
            speed = torch.linalg.vector_norm(velocity, dim=self.CHANNEL_DIM, keepdim=True)
            curvature = self.curvature(velocity)

            derivatives = derivatives.permute(0, 3, 1, 2).flatten(1, 2)      # [B, 6, T]: x, y, ẋ, ẏ, ẍ, ÿ

            return torch.cat([derivatives, speed, curvature], dim=self.CHANNEL_DIM)



class RawFeatures(nn.Module):
    """
        Ablation only (not in model.ipynb): [B, 2, T] raw (x, y) passed through unchanged, in full precision, in place
        of FeatureProjection's 8 Savitzky-Golay features.
    """
    BATCH_DIM = 0
    CHANNEL_DIM = 1
    SPATIAL_DIM = 2
    OUT_CHANNELS = 2

    def forward(self, x):
        with full_precision(x):
            return x.to(DTYPE)
