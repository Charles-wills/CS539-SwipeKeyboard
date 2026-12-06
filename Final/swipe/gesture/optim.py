"""Learning-rate schedule and the Lion optimizer (model.ipynb, cells 15 and 23)."""
import math

import torch


def warmup_cosine(total_steps, warmup_steps, final_ratio):
    """LR multiplier: linear warmup to 1, then cosine decay to final_ratio (paper, Table 10)."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))

        return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


class Lion(torch.optim.Optimizer):
    """
        Lion (Chen et al., 2023), the decoder's optimizer (paper, Table 10): each step moves by the sign of an
        interpolation between the momentum and the gradient, with decoupled weight decay.
    """
    def __init__(self, params, lr, betas, weight_decay):
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if not state:
                    state["exp_avg"] = torch.zeros_like(p)

                momentum = state["exp_avg"]

                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(torch.sign(momentum.lerp(p.grad, 1 - beta1)), alpha=-group["lr"])
                momentum.lerp_(p.grad, 1 - beta2)

        return loss
