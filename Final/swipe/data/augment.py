"""Co-augmentation of trajectories and layouts (model.ipynb, cell 14; paper Sec. 2.2 and Appendix C)."""
import math

import torch
import torch.nn as nn

from ..utils.device import X, Y


class CoAugment(nn.Module):
    """
        Paper Sec. 2.2 and Appendix C: one random geometry per sample, applied identically to the
        trajectory [B, 2, T] and its layout keys [B, K, 2], in order: y-scale, x-scale, shear, flips,
        rotation, translation. Then time reversal of the trajectory together with its target.
    """
    def __init__(self, y_scale, x_scale, shear, flip_p, rotate, translate, reverse_p):
        super().__init__()

        self.y_scale = y_scale
        self.x_scale = x_scale
        self.shear = shear
        self.flip_p = flip_p
        self.rotate = rotate
        self.translate = translate
        self.reverse_p = reverse_p

    @staticmethod
    def _bounds(p, valid):
        """Per-sample min and max of p [B, N] over the valid points."""
        return (
            torch.where(valid, p, math.inf).amin(dim=1, keepdim=True),
            torch.where(valid, p, -math.inf).amax(dim=1, keepdim=True),
        )

    @torch.no_grad()
    def forward(self, x, keys, mask, targets, lengths):
        # x [B, 2, T], keys [B, K, 2], mask [B, K], targets [B, S] (0-padded), lengths [B]
        b, _, t = x.shape
        device, dtype = x.device, x.dtype

        def uniform(low, high):
            return torch.empty((b, 1), device=device, dtype=dtype).uniform_(low, high)

        def coin(p):
            return torch.rand((b, 1), device=device) < p

        points = torch.cat([x.transpose(1, 2), keys.to(dtype)], dim=1)  # [B, T + K, 2]
        valid = torch.cat([mask.new_ones((b, t)), mask], dim=1)          # [B, T + K]
        px, py = points[..., X], points[..., Y]

        # 1-2. contract each axis about the centre of the keyboard
        py = 0.5 + uniform(*self.y_scale) * (py - 0.5)
        px = 0.5 + uniform(*self.x_scale) * (px - 0.5)

        # 3. shear
        px = px + uniform(-self.shear, self.shear) * (py - 0.5)
        py = py + uniform(-self.shear, self.shear) * (px - 0.5)

        # 4. flips
        px = torch.where(coin(self.flip_p), 1 - px, px)
        py = torch.where(coin(self.flip_p), 1 - py, py)

        # 5. rotation about the trajectory centroid, rejected if the content would leave the unit square
        if self.rotate:
            cx = px[:, :t].mean(dim=1, keepdim=True)
            cy = py[:, :t].mean(dim=1, keepdim=True)
            theta = uniform(0, 2 * math.pi)

            rx = cx + theta.cos() * (px - cx) - theta.sin() * (py - cy)
            ry = cy + theta.sin() * (px - cx) + theta.cos() * (py - cy)

            (x_lo, x_hi), (y_lo, y_hi) = self._bounds(rx, valid), self._bounds(ry, valid)
            fits = (x_lo >= 0) & (x_hi <= 1) & (y_lo >= 0) & (y_hi <= 1)

            px = torch.where(fits, rx, px)
            py = torch.where(fits, ry, py)

        # 6. move the joint bounding box to a random position inside the unit square
        if self.translate:
            moved = []

            for p in (px, py):
                lo, hi = self._bounds(p, valid)
                slack = (1 - (hi - lo)).clamp(min=0)
                moved.append(p - lo + uniform(0, 1) * slack)

            px, py = moved

        x = torch.stack([px[:, :t], py[:, :t]], dim=1)
        keys = torch.stack([px[:, t:], py[:, t:]], dim=-1)

        # 7. time reversal: reverse the trajectory and the first `length` target characters
        if self.reverse_p > 0:
            flip = coin(self.reverse_p)                                  # [B, 1]
            x = torch.where(flip.unsqueeze(-1), x.flip(-1), x)

            s = torch.arange(targets.size(1), device=device)
            inside = s < lengths.unsqueeze(1)
            reversed_targets = targets.gather(1, (lengths.unsqueeze(1) - 1 - s).clamp(min=0))
            targets = torch.where(flip & inside, reversed_targets, targets)

        return x, keys, targets, lengths
