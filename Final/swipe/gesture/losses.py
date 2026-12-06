"""
    Losses (model.ipynb, cells 12 and 23): the encoder's CTC + emission penalty, and the decoder's per-sequence CTC,
    Equation 3 slates, LambdaLoss ranking and CR-CTC consistency.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.layout import BLANK
from ..utils.device import DTYPE, INDEX_DTYPE


class SwipeLoss(nn.Module):
    """
        Encoder training loss (paper, Table 10 and Equation 7):
        CTC + α · max(0, ℓ_target − Σ_t λ_t)², with α = 0.05.
    """
    def __init__(self, alpha=0.05, blank=BLANK):
        super().__init__()

        self.alpha = alpha
        self.blank = blank
        self.ctc = nn.CTCLoss(blank=blank, zero_infinity=True)

    def terms(self, log_probs, targets, target_lengths):
        """
            CTC (nn.CTCLoss's mean: per-sample loss over target length, averaged) and the emission
            penalty before α. log_probs [B, T, K + 1], targets [B, S] padded or [sum(target_lengths)].
        """
        log_probs = log_probs.to(DTYPE)
        batch, frames, _ = log_probs.shape

        # ctc_loss has no MPS kernel, so run it on the CPU there
        ctc_device = torch.device("cpu") if log_probs.device.type == "mps" else log_probs.device
        input_lengths = torch.full((batch,), frames, dtype=INDEX_DTYPE, device=ctc_device)

        ctc = self.ctc(
            log_probs.transpose(0, 1).to(ctc_device),  # CTC expects [T, B, C]
            targets.to(ctc_device),
            input_lengths,
            target_lengths.to(ctc_device),
        ).to(log_probs.device)

        emitted = -torch.expm1(log_probs[..., self.blank]).sum(dim=-1)  # Σ_t λ_t, since λ_t = 1 − p(blank)
        shortfall = F.relu(target_lengths.to(log_probs.device, DTYPE) - emitted)

        return ctc, shortfall.square().mean()

    def forward(self, log_probs, targets, target_lengths):
        ctc, emit = self.terms(log_probs, targets, target_lengths)

        return ctc + self.alpha * emit


def ctc_nll(log_probs, targets, lengths, owner=None, blank=BLANK):
    """
        CTC negative log-likelihood of each target sequence, summed over frames.
        log_probs [B, T, C]; targets [N, S] (0-padded) and lengths [N]; owner [N] is the row of log_probs
        each sequence is scored against (default: row n). On MPS it runs on the CPU, like SwipeLoss.
    """
    source = log_probs.device
    device = torch.device("cpu") if source.type == "mps" else source
    log_probs = log_probs.to(device, DTYPE).transpose(0, 1)  # CTC expects [T, B, C]

    if owner is not None:
        log_probs = log_probs.index_select(1, owner.to(device))

    frames, n, _ = log_probs.shape
    width = int(lengths.max())  # trims the padding: CTC's lattice grows with the target width

    return F.ctc_loss(
        log_probs,
        targets[:, :width].to(device),
        torch.full((n,), frames, dtype=INDEX_DTYPE, device=device),
        lengths.to(device),
        blank=blank,
        reduction="none",
        zero_infinity=True,
    ).to(source)


def rank_scores(log_probs, word_ids, target_nll, negative_ids, lexicon, scorer):
    """
        Equation 3 over each swipe's slate: its target word (column 0, reusing its CTC NLL), then negatives.
        log_probs [B, T, C], word_ids [B], target_nll [B], negative_ids [B, k] -> scores [B, 1 + k]
    """
    b, k = negative_ids.shape
    flat = negative_ids.flatten()
    owner = torch.arange(b, device=flat.device).repeat_interleave(k)

    negative_nll = ctc_nll(log_probs, lexicon.targets[flat], lexicon.lengths[flat], owner).view(b, k)
    nll = torch.cat([target_nll.unsqueeze(-1), negative_nll], dim=-1)
    ids = torch.cat([word_ids.unsqueeze(-1), negative_ids], dim=-1)

    return scorer(nll, lexicon.lengths[ids], lexicon.freq[ids])


def lambda_loss(scores, valid, mu, sigma):
    """
        NDCGLoss2++ (LambdaLoss, Wang et al. 2018) as in paper Sec. 2.3, for slates whose column 0 is the
        target (relevance 1) and the rest negatives (relevance 0). Per slate, Σ_k w_k · softplus(−σ (s_0 − s_k))
        with w_k = μ · ΔNDCG2 + ΔLambdaRank from the current ranks; averaged over slates with a negative.
        scores [B, 1 + k], valid [B, 1 + k]
    """
    with torch.no_grad():
        order = scores.masked_fill(~valid, -math.inf).argsort(dim=-1, descending=True)
        rank = order.argsort(dim=-1).to(scores.dtype) + 1  # 1-based position in the slate

        def discount(r):
            return 1 / torch.log2(1 + r)

        # one relevant item, so the gains are G_0 = 1 (the ideal DCG is 1) and G_k = 0
        gap = (rank[:, 1:] - rank[:, :1]).abs()
        ndcg2 = discount(gap) - discount(gap + 1)
        lambdarank = (discount(rank[:, :1]) - discount(rank[:, 1:])).abs()
        weight = mu * ndcg2 + lambdarank

    pairs = (weight * F.softplus(-sigma * (scores[:, :1] - scores[:, 1:]))).masked_fill(~valid[:, 1:], 0)
    slates = valid[:, 1:].any(dim=-1)

    return (pairs.sum(dim=-1) * slates).sum() / slates.sum().clamp(min=1)


def consistency_loss(log_probs_a, log_probs_b):
    """Equation 4: KL(softmax(y_a) ‖ softmax(y_b)) per frame between the two noised views, averaged over frames."""
    return F.kl_div(log_probs_b, log_probs_a, reduction="none", log_target=True).sum(dim=-1).mean()
