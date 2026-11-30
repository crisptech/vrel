"""The training loop: show Vrel real text, measure how wrong it was, nudge every weight."""

import csv
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .data import load_bin
from .generate import load_model, sample
from .model import Vrel, distill_loss, make_config
from .optim import AdamW, clip_grad_norm, lr_at, param_groups
from .tokenizer import Tokenizer


def get_batch(data, batch_size, context, rng, device):
    ix = rng.integers(0, len(data) - context - 1, size=batch_size)
    x = np.stack([data[i : i + context] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + context] for i in ix]).astype(np.int64)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


@torch.no_grad()
def full_loss(model, data, device, batch_size=64):
    """Loss over the whole of `data`, in back-to-back windows. Same answer every time."""
    model.eval()
    T = model.cfg.context
    n = (len(data) - 1) // T
    total, count = 0.0, 0
    for start in range(0, n, batch_size):
        rows = range(start, min(n, start + batch_size))
        x = torch.from_numpy(np.stack([data[r * T : r * T + T] for r in rows]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([data[r * T + 1 : r * T + T + 1] for r in rows]).astype(np.int64)).to(device)
        with autocast(device):
            _, loss = model(x, y)
        total += loss.item() * len(rows)
        count += len(rows)
    model.train()
    return total / max(1, count)


@torch.no_grad()
def quick_loss(model, data, device, batch_size, iters=20, seed=1234):
    """Loss on a fixed set of random windows, for progress logging during training."""
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch_size, model.cfg.context, rng, device)
        with autocast(device):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def sample_text(model, tok, prompt, n=120, seed=0):
    return sample(model, tok, prompt, max_tokens=n, temperature=0.8, top_k=50, seed=seed)


def save_checkpoint(path, model, opt, step, val_loss, tok, extra=None, with_optimizer=True):
    state = {
        "model": model.state_dict(),
        "config": model.config_dict(),
        "step": step,
        "val_loss": val_loss,
        "tokenizer": tok.fingerprint(),
        "extra": extra or {},
    }
    if with_optimizer:
        state["optimizer"] = opt.state_dict()
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(data_dir="data", out_dir="checkpoints", run_dir="runs", preset="small", steps=6000,
          batch_size=32, lr=6e-4, min_lr=6e-5, warmup=200, weight_decay=0.1, grad_clip=1.0,
          eval_every=250, seed=1337, resume=False, prompt="It was a dark and stormy night", about=None,
          teacher=None, distill=0.5, log=print):
    """teacher: path to a trained checkpoint (same tokenizer) for this model to learn from as well as the
    text. distill: the share of the loss that comes from the teacher's guesses."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)  # keep CPU use modest; the GPU does the heavy work
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data_dir, out_dir, run_dir = Path(data_dir), Path(out_dir), Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.load(data_dir / "tokenizer.json")
    train_data = load_bin(data_dir / "train.bin")
    val_data = load_bin(data_dir / "val.bin")

    cfg = make_config(preset, vocab_size=tok.vocab_size)
    model = Vrel(cfg).to(device)
    teach = None
    if teacher:
        teach, t_ck = load_model(teacher, device)
        if t_ck.get("tokenizer") != tok.fingerprint():
            raise ValueError("the teacher was trained with a different tokenizer")
        if teach.cfg.context < cfg.context:
            raise ValueError("the teacher's context is shorter than this model's")
        for p in teach.parameters():
            p.requires_grad_(False)
    opt = AdamW(param_groups(model, weight_decay), lr=lr)
    start_step, best_val = 0, math.inf
    last_path, best_path = out_dir / "last.pt", out_dir / "vrel.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"]
        best_val = ck["extra"].get("best_val", math.inf)
        rng = np.random.default_rng(seed + start_step)
        log(f"resumed from step {start_step}")

    about = dict(about or {})
    if teach is not None:
        about.update(teacher=str(Path(teacher).name), teacher_params=teach.num_params(), distill=distill)
    run_info = {"preset": preset, "params": model.num_params(), "batch": batch_size, "context": cfg.context,
                "steps": steps, "tokens_per_step": batch_size * cfg.context, "prompt": prompt, **about}
    (run_dir / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    log(f"device {device}, {model.num_params():,} parameters, "
        f"{len(train_data):,} train tokens, {len(val_data):,} val tokens")

    log_path = run_dir / "log.csv"
    new_log = not (resume and log_path.exists())
    log_file = open(log_path, "w" if new_log else "a", newline="")
    writer = csv.writer(log_file)
    if new_log:
        writer.writerow(["step", "lr", "train_loss", "val_loss", "tokens_per_s", "elapsed_s"])

    if start_step == 0:
        init_val = full_loss(model, val_data, device)
        init_sample = sample_text(model, tok, prompt)
        (run_dir / "sample_step0.txt").write_text(prompt + init_sample, encoding="utf-8")
        log(f"random init: val loss {init_val:.4f} (perplexity {math.exp(init_val):,.0f})")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    train_time = 0.0
    tokens_done = 0
    tokens_per_step = batch_size * cfg.context
    model.train()
    for step in range(start_step, steps + 1):
        if step % eval_every == 0 or step == steps:
            tr = quick_loss(model, train_data, device, batch_size)
            va = quick_loss(model, val_data, device, batch_size)
            tps = tokens_done / train_time if train_time else 0.0
            writer.writerow([step, f"{opt.lr:.2e}", f"{tr:.4f}", f"{va:.4f}", f"{tps:.0f}", f"{time.time() - t_start:.1f}"])
            log_file.flush()
            log(f"step {step:5d} | train {tr:.4f} | val {va:.4f} | lr {opt.lr:.2e} | {tps:,.0f} tok/s")
            if va < best_val:
                best_val = va
                save_checkpoint(best_path, model, opt, step, va, tok, with_optimizer=False)
            save_checkpoint(last_path, model, opt, step, va, tok, extra={"best_val": best_val})
        if step == steps:
            break
        opt.lr = lr_at(step, lr, warmup, steps, min_lr)
        x, y = get_batch(train_data, batch_size, cfg.context, rng, device)
        t0 = time.time()
        with autocast(device):
            if teach is None:
                _, loss = model(x, y)
            else:
                with torch.no_grad():
                    t_logits, _ = teach(x)
                logits, _ = model(x)
                loss = distill_loss(logits, t_logits, y, distill)
        loss.backward()
        clip_grad_norm(model.parameters(), grad_clip)
        opt.step()
        opt.zero_grad()
        if device == "cuda":
            torch.cuda.synchronize()
        train_time += time.time() - t0
        tokens_done += tokens_per_step
    log_file.close()

    # Final, exact numbers on the best checkpoint.
    best = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    final_val = full_loss(model, val_data, device)
    final_sample = sample_text(model, tok, prompt)
    (run_dir / "sample_final.txt").write_text(prompt + final_sample, encoding="utf-8")
    summary = {
        "params": model.num_params(),
        "best_step": best["step"],
        "val_loss": final_val,
        "perplexity": math.exp(final_val),
        "tokens_seen": tokens_done,
        "train_seconds": train_time,
        "wall_seconds": time.time() - t_start,
        "tokens_per_s": tokens_done / train_time if train_time else 0.0,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0,
    }
    for key in ("trained_on", "teacher", "teacher_params", "distill"):
        if key in about:
            summary[key] = about[key]
    best["extra"] = summary
    torch.save(best, best_path)
    log(f"done: best step {best['step']}, val loss {final_val:.4f} (perplexity {math.exp(final_val):.1f})")
    return summary
