"""
    The fixed-layout decoder over frozen encoder outputs (model.ipynb, cell 22; paper Sec. 2.3 and Figure 3), and the
    Equation 3 word scorer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.device import DTYPE
from .encoder import KeyboardHead


class EncoderEmissions(nn.Module):
    """
        Equation 6 on stored encoder outputs for one fixed layout: [B, T, 1 + n²] -> the decoder input
        x_t = [log p_t ; c_t ; λ_t] [B, T, (K + 1) + n² + 1] (paper, Sec. 2.3). log p_t keeps blank and the
        layout's K real keys, so on QWERTY x_t is 27 + 64 + 1 = 92 wide. Its first K + 1 columns are the
        encoder-only log-emissions.
    """
    def __init__(self, layout, spatial_resolution):
        super().__init__()

        self.num_classes = 1 + len(layout.letters)
        self.out_features = self.num_classes + spatial_resolution**2 + 1
        self.keyboard = KeyboardHead(spatial_resolution)

        keys, mask = layout.tensors("cpu")
        self.register_buffer("keys", keys)
        self.register_buffer("mask", mask)

    def forward(self, features):
        intent, coefficients = features[..., 0].to(DTYPE), features[..., 1:].to(DTYPE)
        log_p = self.keyboard(intent, coefficients, self.keys, self.mask)[..., :self.num_classes]

        return torch.cat([log_p, coefficients, torch.sigmoid(intent).unsqueeze(-1)], dim=-1)


class DFSMNBlock(nn.Module):
    """
        DFSMN-style block (Zhang et al., 2018) on a residual stream of width `hidden`: a linear projection
        to the bottleneck, the FSMN memory p_t + Σ_{i=-c..c} a_i ⊙ p_{t+i} (a depthwise convolution of
        length 2c + 1 on the bottleneck axis), a linear expansion with ReLU, dropout, and the residual sum.
        x [B, T, hidden] -> [B, T, hidden]
    """
    def __init__(self, hidden, bottleneck, context, dropout):
        super().__init__()

        self.project = nn.Linear(hidden, bottleneck, bias=False)
        self.memory = nn.Conv1d(
            in_channels=bottleneck,
            out_channels=bottleneck,
            kernel_size=2 * context + 1,
            padding=context,
            groups=bottleneck,
            bias=False,
        )
        self.expand = nn.Linear(bottleneck, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        p = self.project(x)
        p = p + self.memory(p.transpose(1, 2)).transpose(1, 2)

        return x + self.dropout(F.relu(self.expand(p)))


class FixedLayoutDecoder(nn.Module):
    """
        Paper Sec. 2.3 and Figure 3: x_t [B, T, F] -> projection to H_d -> N_L DFSMN blocks -> zero-initialized
        CTC head, plus the input's log p_t slice through a residual skip: logits y_t [B, T, K + 1].
        The head starts at zero, so y_t = log p_t and the decoder begins as the identity on the encoder.
    """
    def __init__(self, in_features, num_classes, hidden, bottleneck, context, blocks, dropout):
        super().__init__()

        self.config = {
            "in_features": in_features, "num_classes": num_classes, "hidden": hidden,
            "bottleneck": bottleneck, "context": context, "blocks": blocks, "dropout": dropout,
        }
        self.num_classes = num_classes
        self.project = nn.Sequential(nn.Linear(in_features, hidden), nn.ReLU())
        self.blocks = nn.Sequential(*[DFSMNBlock(hidden, bottleneck, context, dropout) for _ in range(blocks)])
        self.head = nn.Linear(hidden, num_classes)

        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return x[..., :self.num_classes] + self.head(self.blocks(self.project(x)))


class WordScorer(nn.Module):
    """
        Equation 3: s(w | y) = −CTC(w | y) / L_w^γ + λ_f · log f_w + β · L_w, with CTC the summed negative
        log-likelihood and log f_w the AOSP frequency field (already a 0-255 log-frequency, Sec. 4.1).
        (γ, λ_f, β) are trained by the decoder's ranking loss with γ frozen (paper, Sec. 2.3).
    """
    def __init__(self, gamma, freq_weight, length_weight, learn_gamma=False):
        super().__init__()

        self.gamma = nn.Parameter(torch.tensor(gamma, dtype=DTYPE), requires_grad=learn_gamma)
        self.freq_weight = nn.Parameter(torch.tensor(freq_weight, dtype=DTYPE))
        self.length_weight = nn.Parameter(torch.tensor(length_weight, dtype=DTYPE))

    def forward(self, nll, lengths, freq):
        lengths = lengths.to(DTYPE)

        return -nll / lengths.pow(self.gamma) + self.freq_weight * freq + self.length_weight * lengths

    @torch.no_grad()
    def clamp_(self):
        """λ_f ≥ 0 after every step (paper, Sec. 2.3)."""
        self.freq_weight.clamp_(min=0)
