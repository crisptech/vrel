"""The Vrel transformer, written from scratch.

PyTorch supplies tensors, automatic gradients and the GPU. Every layer here
(linear, embedding, layer norm, attention, softmax, GELU, dropout, loss) is our
own code built from basic tensor math.
"""

import math
from dataclasses import asdict, dataclass, replace

import torch
from torch import nn


@dataclass
class Config:
    vocab_size: int = 8192
    context: int = 256  # how many tokens the model can see at once
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.1


PRESETS = {
    "small": Config(),
    "tiny": Config(context=128, n_layer=2, n_head=2, d_model=128, dropout=0.0),
}


def make_config(preset="small", **overrides):
    return replace(PRESETS[preset], **overrides)


# ------------------------------------------------------------------ basic math
def softmax(x, dim=-1):
    x = x - x.amax(dim=dim, keepdim=True)
    e = x.exp()
    return e / e.sum(dim=dim, keepdim=True)


def log_softmax(x, dim=-1):
    shifted = x - x.amax(dim=dim, keepdim=True)
    return shifted - shifted.exp().sum(dim=dim, keepdim=True).log()


def cross_entropy(logits, targets):
    """Average negative log-probability of the correct next token."""
    logp = log_softmax(logits.float(), dim=-1)
    return -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()


def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def dropout(x, p, training):
    if not training or p == 0.0:
        return x
    keep = (torch.rand_like(x, dtype=torch.float32) >= p).to(x.dtype)
    return x * keep / (1.0 - p)


# ---------------------------------------------------------------------- layers
class Linear(nn.Module):
    def __init__(self, n_in, n_out, bias=True, std=0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * std)
        self.bias = nn.Parameter(torch.zeros(n_out)) if bias else None

    def forward(self, x):
        y = x @ self.weight.t()
        return y if self.bias is None else y + self.bias


class Embedding(nn.Module):
    def __init__(self, n, d, std=0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n, d) * std)

    def forward(self, idx):
        return self.weight[idx]


class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        mean = x32.mean(dim=-1, keepdim=True)
        var = ((x32 - mean) ** 2).mean(dim=-1, keepdim=True)
        y = (x32 - mean) / torch.sqrt(var + self.eps)
        return y * self.weight + self.bias


class CausalSelfAttention(nn.Module):
    """Each position looks back at itself and earlier positions, never ahead."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = Linear(cfg.d_model, cfg.d_model, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self.p = cfg.dropout
        mask = torch.tril(torch.ones(cfg.context, cfg.context, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        H = self.n_head
        hd = C // H
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, H, hd).transpose(1, 2)  # (B, H, T, hd)
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
        scores = scores.float().masked_fill(~self.mask[:T, :T], float("-inf"))
        att = dropout(softmax(scores, dim=-1), self.p, self.training)
        y = att.to(v.dtype) @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return dropout(self.proj(y), self.p, self.training)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = Linear(4 * cfg.d_model, cfg.d_model, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self.p = cfg.dropout

    def forward(self, x):
        return dropout(self.proj(gelu(self.fc(x))), self.p, self.training)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Vrel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok = Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.d_model)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.cfg.context:
            raise ValueError(f"sequence of {T} tokens is longer than the context of {self.cfg.context}")
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        x = dropout(x, self.cfg.dropout, self.training)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = x @ self.tok.weight.t()  # output layer shares weights with the token embedding
        loss = None
        if targets is not None:
            loss = cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def config_dict(self):
        return asdict(self.cfg)
