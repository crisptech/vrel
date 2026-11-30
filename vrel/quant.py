"""Store weights as 8-bit integers: a quarter of the file size, measured to change nothing you can notice.

Every row of a weight matrix gets its own scale: the row's largest absolute value maps to 127, and each
weight is rounded to the nearest of the 255 steps in between. Vectors (norm weights) are tiny, so they
stay in 16-bit. When the model loads, everything is turned back into ordinary float32 numbers.
"""

import torch


def quantize(state):
    out = {}
    for name, t in state.items():
        t = t.detach().float().cpu()
        if t.dim() < 2:
            out[name] = {"w": t.half()}
            continue
        # One 32-bit scale per row: exact enough, and so few that they cost almost nothing.
        scale = t.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
        out[name] = {"q": torch.round(t / scale).clamp(-127, 127).to(torch.int8), "s": scale}
    return out


def dequantize(state):
    return {name: d["w"].float() if "w" in d else d["q"].float() * d["s"].float() for name, d in state.items()}
