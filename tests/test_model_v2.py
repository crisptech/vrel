"""Tests for the v2 architecture (Vrel 0.2): our attention, RMSNorm, RoPE, SwiGLU and KV cache."""

import math

import torch
import torch.nn.functional as F

from vrel import model as M
from vrel.generate import sample
from vrel.model import Config, Vrel
from vrel.optim import AdamW, param_groups
from vrel.tokenizer import Tokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
V2 = Config(vocab_size=300, context=64, n_layer=2, n_head=4, d_model=64, dropout=0.0, arch="v2")


def test_attention_forward_matches_reference():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 37, 16, dtype=torch.float64) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(M.attention(q, k, v), ref, atol=1e-10)


def test_attention_gradients_match_reference():
    """Our hand-written backward pass must give the same gradients as autograd through the plain math."""
    torch.manual_seed(1)
    q, k, v = (torch.randn(2, 3, 29, 8, dtype=torch.float64, requires_grad=True) for _ in range(3))
    q2, k2, v2 = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    dy = torch.randn(2, 3, 29, 8, dtype=torch.float64)
    (M.attention(q, k, v) * dy).sum().backward()
    (F.scaled_dot_product_attention(q2, k2, v2, is_causal=True) * dy).sum().backward()
    for a, b in ((q, q2), (k, k2), (v, v2)):
        assert torch.allclose(a.grad, b.grad, atol=1e-9)


def test_attention_passes_gradcheck():
    torch.manual_seed(2)
    q, k, v = (torch.randn(1, 2, 6, 4, dtype=torch.float64, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(lambda a, b, c: M.attention(a, b, c), (q, k, v))


def test_rmsnorm_matches_reference():
    n = M.RMSNorm(64)
    with torch.no_grad():
        n.weight.normal_()
    x = torch.randn(3, 5, 64) * 4
    assert torch.allclose(n(x), F.rms_norm(x, (64,), n.weight, eps=1e-6), atol=1e-5)


def test_silu_matches_reference():
    x = torch.linspace(-8, 8, 500)
    assert torch.allclose(M.silu(x), F.silu(x), atol=1e-6)


def test_rope_keeps_length_and_depends_only_on_distance():
    cos, sin = M.rope_tables(64, 16)
    torch.manual_seed(3)
    q, k = torch.randn(16), torch.randn(16)

    def rotated(vec, pos):
        return M.apply_rope(vec.view(1, 1, 1, 16), cos[pos:pos + 1], sin[pos:pos + 1]).view(16)

    assert torch.allclose(rotated(q, 9).norm(), q.norm(), atol=1e-5)  # a rotation never changes length
    a = rotated(q, 10) @ rotated(k, 7)  # 3 apart
    b = rotated(q, 40) @ rotated(k, 37)  # also 3 apart, somewhere else
    assert torch.allclose(a, b, atol=1e-4)
    assert not torch.allclose(a, rotated(q, 10) @ rotated(k, 2), atol=1e-3)  # 8 apart is different


def test_v2_causality():
    torch.manual_seed(0)
    m = Vrel(V2).eval()
    idx = torch.randint(0, 300, (1, 40))
    a, _ = m(idx)
    idx2 = idx.clone()
    idx2[0, 25] = (idx2[0, 25] + 1) % 300
    b, _ = m(idx2)
    assert torch.allclose(a[0, :25], b[0, :25], atol=1e-5)
    assert not torch.allclose(a[0, 25:], b[0, 25:], atol=1e-5)


def test_kv_cache_matches_full_forward():
    """Feeding tokens one at a time through the cache must give the same predictions as one full pass."""
    torch.manual_seed(0)
    m = Vrel(V2).eval()
    idx = torch.randint(0, 300, (1, 30))
    with torch.no_grad():
        full, _ = m(idx)
        cache = m.new_cache()
        first, _ = m(idx[:, :10], cache=cache, offset=0)  # prompt in one go
        steps = [first]
        for t in range(10, 30):
            out, _ = m(idx[:, t:t + 1], cache=cache, offset=t)
            steps.append(out)
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-4)


def test_v2_param_count_and_no_biases():
    m = Vrel(M.make_config("stories"))
    assert 25_000_000 < m.num_params() < 30_000_000
    assert not any(n.endswith("bias") for n, _ in m.named_parameters())


def test_v2_overfits_one_batch():
    torch.manual_seed(0)
    m = Vrel(V2).to(DEVICE)
    opt = AdamW(param_groups(m, 0.0), lr=3e-3)
    x = torch.randint(0, 300, (4, 64), device=DEVICE)
    y = torch.roll(x, -1, dims=1)
    first = None
    for _ in range(300):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            _, loss = m(x, y)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert abs(first - math.log(300)) < 0.3
    assert loss.item() < 0.1


def test_sampling_with_cache_runs_past_the_context():
    tok = Tokenizer.train("once upon a time there was a cat. " * 40, 300)
    torch.manual_seed(0)
    m = Vrel(Config(vocab_size=tok.vocab_size, context=16, n_layer=1, n_head=2, d_model=32, dropout=0.0, arch="v2"))
    pieces = []
    text = sample(m, tok, "once upon", max_tokens=60, seed=0, on_token=pieces.append)
    assert "".join(pieces) == text
    assert sample(m, tok, "once upon", 60, seed=0) == text  # repeatable across the cache restarts


def test_old_checkpoints_still_load():
    """A 0.1 checkpoint's config has no 'arch' field; it must still build the 0.1 model."""
    old_cfg = {"vocab_size": 300, "context": 32, "n_layer": 1, "n_head": 2, "d_model": 32, "dropout": 0.1}
    m = Vrel(Config(**old_cfg))
    assert not m.v2 and hasattr(m, "pos")
