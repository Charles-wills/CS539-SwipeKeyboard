"""
    Keyboard layouts (model.ipynb, cell 3). QWERTY is the dataset's own definition, in the same normalized frame as
    the recorded touches; qwerty() downloads it once (huggingface_hub caches it) instead of at import time.
"""
import functools
import json

import torch

from ..utils.device import DEVICE, DTYPE, MASK_DTYPE


BLANK = 0   # CTC class 0 is blank; class k + 1 is layout key k
K_MAX = 64  # layouts are zero-padded to K_MAX keys (paper, Appendix B)


class Layout:
    """
        Key centres in the same normalized [0, 1]^2 keyboard frame as the touch points,
        zero-padded to k_max keys, with a mask marking the real keys.
    """
    def __init__(self, letters, centers, k_max=K_MAX, radii=None):
        if len(letters) > k_max:
            raise ValueError(f"{len(letters)} keys exceed k_max={k_max}")

        self.letters = letters
        self.char_to_idx = {c: 1 + i for i, c in enumerate(letters)}

        self.keys = torch.zeros((k_max, 2), dtype=DTYPE)
        self.keys[:len(letters)] = torch.tensor(centers, dtype=DTYPE)

        self.mask = torch.zeros(k_max, dtype=MASK_DTYPE)
        self.mask[:len(letters)] = True

        # key half-widths and half-heights, for drawing only (the model sees the centres)
        self.radii = None if radii is None else torch.tensor(radii, dtype=DTYPE)

    @classmethod
    def from_json(cls, path, k_max=K_MAX):
        with open(path) as f:
            keys = json.load(f)["keys"]

        return cls(
            letters=[key["letter"] for key in keys],
            centers=[[key["cx"], key["cy"]] for key in keys],
            k_max=k_max,
            radii=[[key["rx"], key["ry"]] for key in keys] if all("rx" in key for key in keys) else None,
        )

    def tensors(self, device=DEVICE):
        return self.keys.to(device), self.mask.to(device)



LAYOUT_REPO = "futo-org/swipe.futo.org"
LAYOUT_FILE = "swipe-5/layouts/qwerty.json"


@functools.cache
def qwerty(repo_id=LAYOUT_REPO, filename=LAYOUT_FILE):
    """The dataset's QWERTY definition, in the same frame as the recorded touches (model.ipynb's QWERTY)."""
    from huggingface_hub import hf_hub_download

    return Layout.from_json(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename))
