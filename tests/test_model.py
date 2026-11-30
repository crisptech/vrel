import math

import pytest
import torch
import torch.nn.functional as F

from vrel import model as M
from vrel.model import Config, Vrel
from vrel.optim import AdamW, param_groups

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SMALL = Config(vocab_size=300, context=32, n_layer=2, n_head=4, d_model=64, dropout=0.0)


def test_softmax_matches_reference():
    x = torch.randn(4, 7, 50) * 5
    assert torch.allclose(M.softmax(x), torch.softmax(x, -1), atol=1e-6)
    assert torch.allclose(M.log_softmax(x), torch.log_softmax(x, -1), atol=1e-5)


def test_cross_entropy_matches_reference():
    logits = torch.randn(64, 300)
    targets = torch.randint(0, 300, (64,))
    assert torch.allclose(M.cross_entropy(logits, targets), F.cross_entropy(logits, targets), atol=1e-5)


def test_gelu_matches_reference():
    x = torch.linspace(-6, 6, 1000)
    assert torch.allclose(M.gelu(x), F.gelu(x, approximate="tanh"), atol=1e-6)


def test_layernorm_matches_reference():
    ln = M.LayerNorm(64)
    with torch.no_grad():
        ln.weight.normal_()
        ln.bias.normal_()
    x = torch.randn(3, 5, 64) * 3 + 1
    ref = F.layer_norm(x, (64,), ln.weight, ln.bias, eps=1e-5)
    assert torch.allclose(ln(x), ref, atol=1e-5)


def test_linear_and_embedding_match_reference():
    lin = M.Linear(16, 8)
    x = torch.randn(4, 16)
    assert torch.allclose(lin(x), F.linear(x, lin.weight, lin.bias), atol=1e-6)
    emb = M.Embedding(10, 4)
    idx = torch.tensor([[1, 2], [9, 0]])
    assert torch.equal(emb(idx), F.embedding(idx, emb.weight))


def test_attention_matches_reference():
    torch.manual_seed(0)
    attn = M.CausalSelfAttention(SMALL).eval()
    x = torch.randn(2, 20, 64)
    B, T, C = x.shape
    q, k, v = attn.qkv(x).split(C, dim=2)
    q, k, v = (t.view(B, T, 4, 16).transpose(1, 2) for t in (q, k, v))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
    ref = attn.proj(ref)
    assert torch.allclose(attn(x), ref, atol=1e-5)


def test_dropout_scales_and_drops():
    x = torch.ones(100_000)
    y = M.dropout(x, 0.25, training=True)
    assert abs((y == 0).float().mean().item() - 0.25) < 0.01
    assert abs(y.mean().item() - 1.0) < 0.02
    assert torch.equal(M.dropout(x, 0.25, training=False), x)


def test_causality():
    """Changing a later token must not change predictions at any earlier position."""
    torch.manual_seed(0)
    m = Vrel(SMALL).eval()
    idx = torch.randint(0, 300, (1, 32))
    logits_a, _ = m(idx)
    idx2 = idx.clone()
    idx2[0, 20] = (idx2[0, 20] + 1) % 300
    logits_b, _ = m(idx2)
    assert torch.allclose(logits_a[0, :20], logits_b[0, :20], atol=1e-6)
    assert not torch.allclose(logits_a[0, 20:], logits_b[0, 20:], atol=1e-6)


def test_initial_loss_is_uniform_guess():
    torch.manual_seed(0)
    m = Vrel(Config(vocab_size=8192, context=64, n_layer=2, n_head=2, d_model=64, dropout=0.0))
    idx = torch.randint(0, 8192, (8, 64))
    _, loss = m(idx, torch.randint(0, 8192, (8, 64)))
    assert abs(loss.item() - math.log(8192)) < 0.1  # 9.01: knows nothing yet


def test_param_count_small_preset():
    m = Vrel(M.make_config("small"))
    assert 13_000_000 < m.num_params() < 16_000_000


def test_rejects_too_long_input():
    m = Vrel(SMALL)
    with pytest.raises(ValueError):
        m(torch.zeros(1, 33, dtype=torch.long))


def test_overfits_one_batch():
    """With nothing else to learn, a working model should memorize one batch almost perfectly."""
    torch.manual_seed(0)
    m = Vrel(SMALL).to(DEVICE)
    opt = AdamW(param_groups(m, 0.0), lr=3e-3)
    x = torch.randint(0, 300, (4, 32), device=DEVICE)
    y = torch.roll(x, -1, dims=1)
    first = None
    for _ in range(300):
        _, loss = m(x, y)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert first > 5.0
    assert loss.item() < 0.1


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    m = Vrel(SMALL).eval()
    torch.save({"model": m.state_dict(), "config": m.config_dict()}, tmp_path / "m.pt")
    ck = torch.load(tmp_path / "m.pt", weights_only=True)
    m2 = Vrel(Config(**ck["config"])).eval()
    m2.load_state_dict(ck["model"])
    idx = torch.randint(0, 300, (2, 32))
    assert torch.equal(m(idx)[0], m2(idx)[0])
