"""The Vrel transformer, written from scratch.

PyTorch supplies tensors, automatic gradients and the GPU. Every layer here
(linear, embedding, norms, attention, rotary positions, activations, dropout,
loss) is our own code built from basic tensor math.

Two architectures:
- "gpt2" (Vrel 0.1): LayerNorm, learned positions, GELU MLP, biases.
- "v2" (Vrel 0.2+): RMSNorm, rotary positions (RoPE), SwiGLU MLP, no biases,
  memory-efficient attention for training and a KV cache for fast generation.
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
    arch: str = "gpt2"  # checkpoints saved before 0.2 have no arch field and load as gpt2


PRESETS = {
    "small": Config(),
    "tiny": Config(context=128, n_layer=2, n_head=2, d_model=128, dropout=0.0),
    "stories": Config(vocab_size=4096, context=512, n_layer=8, n_head=8, d_model=512, dropout=0.0, arch="v2"),
    "stories-tiny": Config(vocab_size=4096, context=128, n_layer=2, n_head=2, d_model=128, dropout=0.0, arch="v2"),
    # Half the size of "stories" (14.0M parameters), meant to learn from it as a teacher.
    "mini": Config(vocab_size=4096, context=512, n_layer=7, n_head=6, d_model=384, dropout=0.0, arch="v2"),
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


def distill_loss(logits, teacher_logits, targets, weight):
    """Learn from the real next token and from a teacher model's guesses at the same time.

    The teacher gives a full spread of likely next tokens, not just the one that happened, which is
    much richer to learn from. `weight` is the share of the loss that comes from the teacher (0 to 1).
    The teacher part is the KL divergence: how far our spread is from the teacher's.
    """
    logp = log_softmax(logits.float(), dim=-1)
    hard = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()
    if weight <= 0:
        return hard
    t_logp = log_softmax(teacher_logits.float(), dim=-1)
    kl = (t_logp.exp() * (t_logp - logp)).sum(dim=-1).mean()
    return (1 - weight) * hard + weight * kl


def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def silu(x):
    return x / (1.0 + torch.exp(-x))


def dropout(x, p, training):
    if not training or p == 0.0:
        return x
    keep = (torch.rand_like(x, dtype=torch.float32) >= p).to(x.dtype)
    return x * keep / (1.0 - p)


def causal_mask(t_q, t_k, device, offset=0):
    """True where a query may NOT look: keys later than the query's own position."""
    q_pos = torch.arange(t_q, device=device)[:, None] + offset
    k_pos = torch.arange(t_k, device=device)[None, :]
    return k_pos > q_pos


# ------------------------------------------------------------------- attention
def _acc_dtype(t):
    """Accumulate in at least 32-bit floats (64-bit stays 64-bit)."""
    return torch.promote_types(t.dtype, torch.float32)


class _CausalAttention(torch.autograd.Function):
    """softmax(q k^T * scale, causal) v, without keeping the T x T grid for backward.

    Forward saves only q, k, v, the output and one log-sum-exp per row. Backward
    recomputes the attention weights from those, one layer at a time, so memory
    for the score grid is needed for a single layer instead of every layer at once.
    The gradient formulas are the standard ones for softmax attention.
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, scale):
        T = q.size(-2)
        acc = _acc_dtype(q)
        mask = causal_mask(T, T, q.device)
        s = (q @ k.transpose(-2, -1)).to(acc) * scale
        s.masked_fill_(mask, float("-inf"))
        m = s.amax(dim=-1, keepdim=True)
        p = (s - m).exp_()
        denom = p.sum(dim=-1, keepdim=True)
        lse = m + denom.log()
        p = (p / denom).to(v.dtype)
        y = p @ v
        ctx.save_for_backward(q, k, v, y, lse)
        ctx.scale = scale
        return y

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, dy):
        q, k, v, y, lse = ctx.saved_tensors
        scale = ctx.scale
        T = q.size(-2)
        acc = _acc_dtype(q)
        s = (q @ k.transpose(-2, -1)).to(acc) * scale
        s.masked_fill_(causal_mask(T, T, q.device), float("-inf"))
        p = (s - lse).exp_()  # the forward's attention weights, recomputed
        del s
        dy = dy.to(v.dtype)
        dv = p.to(v.dtype).transpose(-2, -1) @ dy
        dp = (dy @ v.transpose(-2, -1)).to(acc)
        row = (dy.to(acc) * y.to(acc)).sum(dim=-1, keepdim=True)
        ds = (p * (dp - row) * scale).to(q.dtype)
        del p, dp
        dq = ds @ k
        dk = ds.transpose(-2, -1) @ q
        return dq, dk, dv, None


def attention(q, k, v):
    return _CausalAttention.apply(q, k, v, 1.0 / math.sqrt(q.size(-1)))


def rope_tables(context, head_dim, device=None, base=10000.0):
    """cos and sin tables for rotary position encoding, shape (context, head_dim / 2)."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(context, device=device, dtype=torch.float32), inv)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate each (first-half, second-half) pair of features by an angle that grows with position.

    x: (B, H, T, hd); cos, sin: (T, hd/2). Dot products between rotated queries and keys
    then depend only on how far apart two tokens are, not on where they are.
    """
    half = x.size(-1) // 2
    x32 = x.float()
    x1, x2 = x32[..., :half], x32[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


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


class RMSNorm(nn.Module):
    """Scale each vector to unit root-mean-square, then by a learned gain. No mean, no bias."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        y = x32 * torch.rsqrt((x32 * x32).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype) if x.dtype != torch.float32 else y * self.weight


class CausalSelfAttention(nn.Module):
    """Each position looks back at itself and earlier positions, never ahead."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.v2 = cfg.arch == "v2"
        self.n_head = cfg.n_head
        bias = not self.v2
        self.qkv = Linear(cfg.d_model, 3 * cfg.d_model, bias=bias)
        self.proj = Linear(cfg.d_model, cfg.d_model, bias=bias, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self.p = cfg.dropout
        if not self.v2:
            mask = torch.tril(torch.ones(cfg.context, cfg.context, dtype=torch.bool))
            self.register_buffer("mask", mask, persistent=False)

    def forward(self, x, rope=None, cache=None, offset=0):
        B, T, C = x.shape
        H = self.n_head
        hd = C // H
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, H, hd).transpose(1, 2)  # (B, H, T, hd)
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)
        if not self.v2:
            scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
            scores = scores.float().masked_fill(~self.mask[:T, :T], float("-inf"))
            att = dropout(softmax(scores, dim=-1), self.p, self.training)
            y = att.to(v.dtype) @ v
        else:
            cos, sin = rope
            q = apply_rope(q, cos[offset:offset + T], sin[offset:offset + T])
            k = apply_rope(k, cos[offset:offset + T], sin[offset:offset + T])
            if cache is None:
                y = attention(q, k, v)
            else:  # generation: attend over everything cached so far plus the new positions
                if cache.get("k") is not None:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v
                s = (q @ k.transpose(-2, -1)).float() * (1.0 / math.sqrt(hd))
                s = s.masked_fill(causal_mask(T, k.size(2), x.device, offset), float("-inf"))
                y = softmax(s, dim=-1).to(v.dtype) @ v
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


class SwiGLU(nn.Module):
    """A gated MLP: one projection decides how much of another to let through."""

    def __init__(self, cfg):
        super().__init__()
        hidden = 64 * math.ceil(8 * cfg.d_model / 3 / 64)  # same parameter count as a 4x GELU MLP
        self.gate = Linear(cfg.d_model, hidden, bias=False)
        self.up = Linear(cfg.d_model, hidden, bias=False)
        self.down = Linear(hidden, cfg.d_model, bias=False, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self.p = cfg.dropout

    def forward(self, x):
        return dropout(self.down(silu(self.gate(x)) * self.up(x)), self.p, self.training)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        v2 = cfg.arch == "v2"
        self.ln1 = RMSNorm(cfg.d_model) if v2 else LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model) if v2 else LayerNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg) if v2 else MLP(cfg)

    def forward(self, x, rope=None, cache=None, offset=0):
        x = x + self.attn(self.ln1(x), rope, cache, offset)
        x = x + self.mlp(self.ln2(x))
        return x


class Vrel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.arch not in ("gpt2", "v2"):
            raise ValueError(f"unknown architecture {cfg.arch!r}")
        self.cfg = cfg
        self.v2 = cfg.arch == "v2"
        self.tok = Embedding(cfg.vocab_size, cfg.d_model)
        if self.v2:
            cos, sin = rope_tables(cfg.context, cfg.d_model // cfg.n_head)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.pos = Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.d_model) if self.v2 else LayerNorm(cfg.d_model)

    def forward(self, idx, targets=None, cache=None, offset=0):
        """cache: None for training, or a list (one dict per layer) for step-by-step generation.
        offset: how many positions are already in the cache."""
        B, T = idx.shape
        if offset + T > self.cfg.context:
            raise ValueError(f"sequence of {offset + T} tokens is longer than the context of {self.cfg.context}")
        if cache is not None and not self.v2:
            raise ValueError("the KV cache needs the v2 architecture")
        x = self.tok(idx)
        rope = None
        if self.v2:
            rope = (self.rope_cos, self.rope_sin)
        else:
            x = x + self.pos(torch.arange(T, device=idx.device))
        x = dropout(x, self.cfg.dropout, self.training)
        for i, block in enumerate(self.blocks):
            x = block(x, rope, None if cache is None else cache[i], offset)
        x = self.ln_f(x)
        logits = x @ self.tok.weight.t()  # output layer shares weights with the token embedding
        loss = None
        if targets is not None:
            loss = cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def new_cache(self):
        return [{} for _ in range(self.cfg.n_layer)]

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def config_dict(self):
        return asdict(self.cfg)
