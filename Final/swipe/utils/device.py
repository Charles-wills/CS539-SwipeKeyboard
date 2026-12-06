"""
    Device, dtypes, mixed precision and seeding (model.ipynb, cell 1).

    DEVICE is chosen once, at import: cuda, then mps, then cpu. Set SWIPE_DEVICE (cpu, mps, cuda) before the first
    import of swipe to force one; the CLI's --device does this, and the tests use the CPU.
"""
import os
import random

import torch

X = 0
Y = 1

SEED = 0


def select_device(name=None):
    """cuda > mps > cpu, or the device named by `name` / SWIPE_DEVICE."""
    name = name or os.environ.get("SWIPE_DEVICE") or "auto"

    if name == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

    return torch.device(name)


DEVICE = select_device()

DTYPE = torch.float32       # parameters, buffers, features and the spatial head
INDEX_DTYPE = torch.long    # targets, lengths and class indices
MASK_DTYPE = torch.bool     # layout key mask

# Mixed precision as in the paper (Table 9): fp16 backbone, fp32 spatial head.
# Only enabled on CUDA; a training loop using it needs torch.amp.GradScaler.
AMP_ENABLED = DEVICE.type == "cuda"
AMP_DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.bfloat16


def autocast(enabled=AMP_ENABLED):
    return torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=enabled)


def full_precision(x):
    """Turns autocast off on x's device for the block it wraps."""
    return torch.autocast(device_type=x.device.type, enabled=False)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS


def describe():
    return f"device={DEVICE} dtype={DTYPE} amp={AMP_DTYPE if AMP_ENABLED else 'off'}"
