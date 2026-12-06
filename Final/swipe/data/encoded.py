"""
    The frozen encoder's outputs as the decoder's training data (model.ipynb, cell 21), with save/load so they are
    computed once per encoder checkpoint (`swipe encode-features`).
"""
import os

import torch

from ..utils.device import DEVICE, DTYPE, INDEX_DTYPE, SEED, autocast


FEATURE_STORAGE_DTYPE = torch.float16  # stored encoder outputs: ~3.8 GB for the training split instead of ~7.6


class EncodedSwipes:
    """
        A split as the decoder sees it (paper, Sec. 2.3): the frozen encoder's outputs, computed once and
        without augmentation, x [N, T_OUT, 1 + N²] (the intention logit, then c_t), with targets [N, T_OUT],
        lengths [N] and each target word's lexicon id [N]. They stay layout-free until Equation 6.
    """
    def __init__(self, x, targets, lengths, word_ids):
        self.x = x
        self.targets = targets
        self.lengths = lengths
        self.word_ids = word_ids

    @classmethod
    @torch.no_grad()
    def encode(cls, encoder, swipes, word_ids, batch_size, device=DEVICE):
        encoder.eval()
        chunks = []

        for x, _, _ in swipes.batches(batch_size):
            with autocast():
                intent, coefficients = encoder.encode(x.to(device))

            chunks.append(torch.cat([intent.unsqueeze(-1), coefficients], dim=-1).to(FEATURE_STORAGE_DTYPE))

        return cls(torch.cat(chunks), swipes.targets.to(device), swipes.lengths.to(device), word_ids.to(device))

    def save(self, path):
        """Writes the split to `path` atomically, on the CPU; load() reads it back."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({name: getattr(self, name).cpu() for name in ("x", "targets", "lengths", "word_ids")}, path + ".tmp")
        os.replace(path + ".tmp", path)

    @classmethod
    def load(cls, path, device=DEVICE):
        return cls(**{name: value.to(device) for name, value in torch.load(path).items()})

    def to(self, device):
        return EncodedSwipes(self.x.to(device), self.targets.to(device), self.lengths.to(device), self.word_ids.to(device))

    def __len__(self):
        return self.x.size(0)

    def head(self, n):
        return EncodedSwipes(self.x[:n], self.targets[:n], self.lengths[:n], self.word_ids[:n])

    def batches(self, batch_size, shuffle=False, drop_last=False, seed=SEED):
        n = len(self)

        if shuffle:
            order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(self.x.device)
        else:
            order = torch.arange(n, device=self.x.device)

        stop = n - n % batch_size if drop_last else n

        for start in range(0, stop, batch_size):
            index = order[start:start + batch_size]

            yield (
                self.x[index].to(DTYPE),
                self.targets[index].to(INDEX_DTYPE),
                self.lengths[index].to(INDEX_DTYPE),
                self.word_ids[index],
            )
