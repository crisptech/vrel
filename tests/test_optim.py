import math

import torch

from vrel.optim import AdamW, clip_grad_norm, lr_at


def test_adamw_matches_reference():
    torch.manual_seed(0)
    a = [torch.randn(10, 5, requires_grad=True), torch.randn(5, requires_grad=True)]
    b = [p.detach().clone().requires_grad_(True) for p in a]
    ours = AdamW([{"params": a, "weight_decay": 0.1}], lr=1e-2, betas=(0.9, 0.95), eps=1e-8)
    ref = torch.optim.AdamW(b, lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    for step in range(25):
        g = [torch.randn_like(p) for p in a]
        for p, gi in zip(a, g):
            p.grad = gi.clone()
        for p, gi in zip(b, g):
            p.grad = gi.clone()
        ours.step()
        ref.step()
    for p, q in zip(a, b):
        assert torch.allclose(p, q, atol=1e-6)


def test_adamw_state_round_trip():
    p = torch.randn(3, requires_grad=True)
    opt = AdamW([{"params": [p]}], lr=0.1)
    p.grad = torch.ones(3)
    opt.step()
    state = opt.state_dict()
    q = p.detach().clone().requires_grad_(True)
    opt2 = AdamW([{"params": [q]}], lr=0.5)
    opt2.load_state_dict(state)
    assert opt2.t == 1 and opt2.lr == 0.1
    assert torch.equal(opt2.m[0][0], opt.m[0][0])


def test_clip_matches_reference():
    torch.manual_seed(0)
    a = [torch.randn(20, requires_grad=True) for _ in range(3)]
    b = [p.detach().clone().requires_grad_(True) for p in a]
    for p, q in zip(a, b):
        g = torch.randn(20) * 10
        p.grad, q.grad = g.clone(), g.clone()
    n1 = clip_grad_norm(a, 1.0)
    n2 = torch.nn.utils.clip_grad_norm_(b, 1.0)
    assert torch.allclose(n1, n2, atol=1e-5)
    for p, q in zip(a, b):
        assert torch.allclose(p.grad, q.grad, atol=1e-6)


def test_lr_schedule():
    assert math.isclose(lr_at(0, 1.0, 10, 100, 0.1), 0.1)
    assert math.isclose(lr_at(9, 1.0, 10, 100, 0.1), 1.0)
    assert math.isclose(lr_at(10, 1.0, 10, 100, 0.1), 1.0)
    assert math.isclose(lr_at(55, 1.0, 10, 100, 0.1), 0.55)
    assert math.isclose(lr_at(100, 1.0, 10, 100, 0.1), 0.1)
