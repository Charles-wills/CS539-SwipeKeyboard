"""Lexicon-free best-path CTC decoding (model.ipynb, cell 15)."""
import torch

from ..data.layout import BLANK


def greedy_decode(log_probs, blank=BLANK):
    """
        Best-path CTC decoding: argmax per frame, merge repeats, drop blanks.
        log_probs [B, T, C] -> decoded [B, T] (0-padded), lengths [B]
    """
    best = log_probs.argmax(dim=-1)
    keep = best != blank
    keep[:, 1:] &= best[:, 1:] != best[:, :-1]

    frames = best.size(1)
    position = torch.where(keep, keep.cumsum(dim=1) - 1, frames)  # dropped frames go to a spare column
    decoded = torch.zeros((best.size(0), frames + 1), dtype=best.dtype, device=best.device)
    decoded.scatter_(1, position, torch.where(keep, best, 0))

    return decoded[:, :frames], keep.sum(dim=1)
