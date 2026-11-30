"""Make Vrel write: load a checkpoint and sample text one token at a time."""

import codecs
import json
import os
from pathlib import Path

import torch

from .model import Config, Vrel, softmax
from .quant import dequantize
from .tokenizer import Tokenizer


def pick_device(device=None):
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(ckpt_path, device=None):
    device = pick_device(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = Vrel(Config(**ckpt["config"])).to(device)
    # Exports store 8-bit weights ("model_int8"); training checkpoints store float32 ("model").
    model.load_state_dict(dequantize(ckpt["model_int8"]) if "model_int8" in ckpt else ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def sample(model, tok, prompt="", max_tokens=200, temperature=0.8, top_k=50, seed=None,
           on_token=None, should_stop=None):
    """Continue `prompt`. Calls on_token(text) as each piece is ready; returns the new text."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    ids = [tok.eot_id] + tok.encode(prompt)  # start a new story, as in training
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed if seed is not None else int.from_bytes(os.urandom(8), "little") >> 1)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    out = []

    def emit(piece):
        if piece:
            out.append(piece)
            if on_token is not None:
                on_token(piece)

    ctx = model.cfg.context
    cache, pos = None, 0

    def prefill(window):
        """Fill a fresh KV cache with `window` and return the logits for the next token."""
        nonlocal cache, pos
        cache = model.new_cache()
        pos = window.size(1)
        return model(window, cache=cache, offset=0)[0][:, -1, :]

    if model.v2:
        next_logits = prefill(idx[:, -ctx:])

    for _ in range(max_tokens):
        if should_stop is not None and should_stop():
            break
        if model.v2:
            logits = next_logits.float()
        else:  # 0.1 architecture: no cache, re-read the whole window every step
            logits = model(idx[:, -ctx:])[0][:, -1, :].float()
        if temperature <= 0:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k and top_k < logits.size(-1):
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(softmax(logits, dim=-1), 1, generator=gen)
        t = int(nxt)
        if t == tok.eot_id:
            break
        idx = torch.cat([idx, nxt], dim=1)
        emit(decoder.decode(tok.token_bytes(t)))
        if model.v2:
            if pos + 1 > ctx:  # window full: restart the cache from the most recent half
                next_logits = prefill(idx[:, -(ctx // 2):])
            else:  # only the new token goes through the model; earlier ones come from the cache
                next_logits = model(nxt, cache=cache, offset=pos)[0][:, -1, :]
                pos += 1
    emit(decoder.decode(b"", final=True))
    model.train(was_training)
    return "".join(out)


class Runner:
    """A loaded model plus its tokenizer, ready to generate."""

    def __init__(self, ckpt_path, tokenizer_path, device=None):
        self.device = pick_device(device)
        self.model, self.ckpt = load_model(ckpt_path, self.device)
        self.tok = Tokenizer.load(tokenizer_path)
        if self.ckpt.get("tokenizer") and self.ckpt["tokenizer"] != self.tok.fingerprint():
            raise ValueError("this tokenizer does not match the one the model was trained with")

    def generate(self, prompt="", max_tokens=200, temperature=0.8, top_k=50, seed=None,
                 on_token=None, should_stop=None):
        return sample(self.model, self.tok, prompt, max_tokens, temperature, top_k, seed, on_token, should_stop)


def load(path, device=None):
    """Entry point for the shared model contract: `path` is an exported model folder."""
    path = Path(path)
    manifest = json.loads((path / "model.json").read_text(encoding="utf-8"))
    return Runner(path / manifest["weights"], path / manifest["tokenizer"], device=device)
