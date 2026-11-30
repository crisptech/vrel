"""Training helpers written from scratch: AdamW, gradient clipping, LR schedule."""

import math

import torch


class AdamW:
    """Adam with decoupled weight decay.

    groups: list of {"params": [...], "weight_decay": float}
    """

    def __init__(self, groups, lr=6e-4, betas=(0.9, 0.95), eps=1e-8):
        self.groups = [{"params": list(g["params"]), "weight_decay": g.get("weight_decay", 0.0)} for g in groups]
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.t = 0
        self.m = [[torch.zeros_like(p) for p in g["params"]] for g in self.groups]
        self.v = [[torch.zeros_like(p) for p in g["params"]] for g in self.groups]

    def zero_grad(self):
        for g in self.groups:
            for p in g["params"]:
                p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        step_size = self.lr / bc1
        for gi, g in enumerate(self.groups):
            wd = g["weight_decay"]
            for pi, p in enumerate(g["params"]):
                if p.grad is None:
                    continue
                grad = p.grad
                m = self.m[gi][pi]
                v = self.v[gi][pi]
                if wd:
                    p.mul_(1.0 - self.lr * wd)
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                denom = (v.sqrt() / math.sqrt(bc2)).add_(self.eps)
                p.addcdiv_(m, denom, value=-step_size)

    def state_dict(self):
        return {"t": self.t, "lr": self.lr, "m": self.m, "v": self.v}

    def load_state_dict(self, state):
        self.t = state["t"]
        self.lr = state["lr"]
        for gi in range(len(self.groups)):
            for pi in range(len(self.groups[gi]["params"])):
                self.m[gi][pi].copy_(state["m"][gi][pi])
                self.v[gi][pi].copy_(state["v"][gi][pi])


def param_groups(model, weight_decay):
    """Matrices get weight decay; biases and layer-norm gains do not."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def clip_grad_norm(params, max_norm):
    """Scale all gradients down together if their combined length exceeds max_norm."""
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef.to(g.dtype))
    return total


def lr_at(step, max_lr, warmup, total, min_lr):
    """Linear warmup, then cosine decay from max_lr down to min_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
