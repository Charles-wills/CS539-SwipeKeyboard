"""
    Swipe preprocessing (model.ipynb, cell 4, and kept_rows from cell 35): filtering, resampling onto a 60 Hz grid
    and then T_IN points, and the SwipeTensors container. prepare_swipe's trajectory half is resample_points, so
    live input (the demo) goes through exactly the training preprocessing.
"""
import os

import torch
import torch.nn.functional as F

from ..utils.device import DTYPE, INDEX_DTYPE, SEED
from .layout import BLANK, qwerty


T_IN = 64        # points after resampling (paper, Sec. 2.1)
T_OUT = 32       # frames after the 2x adapter
FREQUENCY = 60   # Hz, the dataset's modal sampling rate


TRAJECTORY_STORAGE_DTYPE = torch.float32
TARGET_STORAGE_DTYPE = torch.uint8  # class indices and lengths fit in a byte (K_MAX + 1 <= 256)


def prepare_swipe(word, points, char_to_idx, num_points=T_IN, frequency=FREQUENCY, max_frames=T_OUT):
    """
        One raw swipe -> (xy [2, num_points], target [L]) in storage dtypes, or None if it fails a filter.
        Resamples linearly onto a `frequency` Hz grid, then onto num_points evenly spaced points.
    """
    # keep the swipeable characters and drop targets with fewer than two (paper, Sec. 4.1)
    target = [char_to_idx[c] for c in (word or "").lower() if c in char_to_idx]

    if len(target) < 2 or not points or len(points) < 2:
        return None

    # CTC needs one frame per character plus a blank between repeated characters
    repeats = sum(a == b for a, b in zip(target, target[1:]))
    if len(target) + repeats > max_frames:
        return None

    resampled = resample_points(points, num_points, frequency)
    if resampled is None:
        return None

    return resampled, torch.tensor(target, dtype=TARGET_STORAGE_DTYPE)


def resample_points(points, num_points=T_IN, frequency=FREQUENCY):
    """
        The trajectory half of prepare_swipe, for a swipe without a known word (live input): points is a list of
        {"x", "y", "t"} in the dataset frame (x, y normalized by the canvas size, t in milliseconds).
        Returns xy [2, num_points] in the storage dtype, or None if it fails a filter.
    """
    if not points or len(points) < 2:
        return None

    # Timestamps are epoch milliseconds: subtract in int64 before converting,
    # because float32 cannot resolve milliseconds at ~1.7e12.
    t = torch.tensor([p["t"] for p in points], dtype=torch.int64)
    if (t.diff() < 0).any():
        return None

    xy = torch.tensor([[p["x"], p["y"]] for p in points], dtype=torch.float64)

    # average the points that share a timestamp, so time is strictly increasing
    t, inverse, counts = torch.unique_consecutive(t, return_inverse=True, return_counts=True)
    if len(t) < 2:
        return None
    xy = torch.zeros((len(t), 2), dtype=xy.dtype).index_add_(0, inverse, xy) / counts.unsqueeze(-1)

    t = (t - t[0]).to(torch.float64) / 1000.0

    step = 1.0 / frequency
    grid = torch.arange(int(t[-1].item() // step) + 1, dtype=torch.float64) * step

    r = torch.searchsorted(t, grid).clamp(1, len(t) - 1)
    l = r - 1
    alpha = ((grid - t[l]) / (t[r] - t[l])).unsqueeze(-1)
    uniform = torch.lerp(xy[l], xy[r], alpha)  # [steps, 2]

    resampled = F.interpolate(
        uniform.T.unsqueeze(0),
        size=num_points,
        mode="linear",
        align_corners=True
    ).squeeze(0)

    return resampled.to(TRAJECTORY_STORAGE_DTYPE)


class SwipeTensors:
    """
        Preprocessed swipes: x [N, 2, T_IN], targets [N, T_OUT] (0-padded), lengths [N].
        Batches are indexed straight from these tensors, so a whole split can sit on the GPU.
    """
    def __init__(self, x, targets, lengths):
        self.x = x
        self.targets = targets
        self.lengths = lengths

    def __len__(self):
        return self.x.size(0)

    def to(self, device):
        return SwipeTensors(self.x.to(device), self.targets.to(device), self.lengths.to(device))

    def head(self, n):
        return SwipeTensors(self.x[:n], self.targets[:n], self.lengths[:n])

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"x": self.x, "targets": self.targets, "lengths": self.lengths}, path)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path))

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
            )


def preprocess(hf_split, layout=None, cache=None, max_frames=T_OUT):
    """Filters and resamples a split once, saving the result to `cache` if given."""
    if cache is not None and os.path.exists(cache):
        return SwipeTensors.load(cache)

    layout = layout or qwerty()

    rows = hf_split.select_columns(["word", "data"]) if hasattr(hf_split, "select_columns") else hf_split
    xs, targets, lengths = [], [], []

    for row in rows:
        sample = prepare_swipe(row["word"], row["data"], layout.char_to_idx, max_frames=max_frames)

        if sample is None:
            continue

        xy, target = sample
        xs.append(xy)
        targets.append(F.pad(target, (0, max_frames - len(target)), value=BLANK))
        lengths.append(len(target))

    data = SwipeTensors(
        torch.stack(xs),
        torch.stack(targets),
        torch.tensor(lengths, dtype=TARGET_STORAGE_DTYPE),
    )
    print(f"kept {len(data):,} of {len(hf_split):,} swipes")

    if cache is not None:
        data.save(cache)

    return data


def kept_rows(hf_split, layout=None, max_frames=T_OUT, cache=None):
    """
        Indices of the rows preprocess keeps, in its order: the same prepare_swipe filter, so row k of the
        SwipeTensors is row kept_rows[k] of the split, with its sentence and word_idx.
    """
    if cache is not None and os.path.exists(cache):
        return torch.load(cache)

    layout = layout or qwerty()

    rows = hf_split.select_columns(["word", "data"])
    kept = [i for i, row in enumerate(rows) if prepare_swipe(row["word"], row["data"], layout.char_to_idx, max_frames=max_frames) is not None]

    if cache is not None:
        torch.save(kept, cache)

    return kept
