"""The TinyStories dataset: download, clean, train the tokenizer, encode to token files.

TinyStories (roneneldan/TinyStories on Hugging Face, license CDLA-Sharing-1.0) is about
2.7 million short, simple English stories written by GPT-4. Vrel only reads them: the
model and every weight in it are still trained from scratch here.
"""

import os
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .tokenizer import EOT, Tokenizer

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {
    "train": ("TinyStoriesV2-GPT4-train.txt", 2_227_753_162),
    "valid": ("TinyStoriesV2-GPT4-valid.txt", 22_502_601),
}
USER_AGENT = "vrel-data-fetch/0.2"

# Curly quotes become straight ones, so the model does not learn two spellings of every quote.
_TRANSLATE = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
_TRANSLATE.update({c: None for c in range(0x80, 0xA0)})  # stray control characters


def clean(text):
    return text.translate(_TRANSLATE).strip()


def download(folder, log=print):
    """Fetch the train and validation files, resuming partial downloads. Skips complete files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, size in FILES.values():
        dest = folder / name
        have = dest.stat().st_size if dest.exists() else 0
        if have == size:
            continue
        req = urllib.request.Request(BASE_URL + name, headers={"User-Agent": USER_AGENT, "Range": f"bytes={have}-"})
        log(f"  downloading {name} ({size / 1e9:.2f} GB) ...")
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "ab" if have else "wb") as f:
            if have and resp.status != 206:
                f.truncate(0)  # server ignored the resume request; start over
            while chunk := resp.read(1 << 20):
                f.write(chunk)
        if dest.stat().st_size != size:
            raise OSError(f"{name}: got {dest.stat().st_size:,} bytes, expected {size:,}; run again to resume")


def iter_stories(path, block=1 << 23):
    """Yield cleaned stories one at a time without reading the whole file into memory."""
    buf = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            data = f.read(block)
            if not data:
                break
            buf += data
            parts = buf.split(EOT)
            buf = parts.pop()  # the last piece may be cut off mid-story
            for p in parts:
                s = clean(p)
                if s:
                    yield s
    s = clean(buf)
    if s:
        yield s


def tokenizer_sample(path, max_chars):
    out, n = [], 0
    for s in iter_stories(path):
        out.append(s)
        n += len(s) + 1
        if n >= max_chars:
            break
    return "\n".join(out)


_worker_tok = None


def _init_worker(tok_path):
    global _worker_tok
    _worker_tok = Tokenizer.load(tok_path)


def _encode_batch(stories):
    ids = []
    for s in stories:
        ids.extend(_worker_tok.encode_ordinary(s))
        ids.append(_worker_tok.eot_id)
    return np.array(ids, dtype=np.uint16)


def _batches(path, size=2000):
    batch = []
    for s in iter_stories(path):
        batch.append(s)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def encode_file(src, dest, tok_path, workers, log=print):
    """Encode every story to `dest` as uint16 tokens, each story followed by the EOT token."""
    t0 = time.time()
    n_tokens = n_stories = 0
    tmp = Path(str(dest) + ".tmp")
    with Pool(workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool, open(tmp, "wb") as f:
        for i, arr in enumerate(pool.imap(_encode_batch, _batches(src), chunksize=4)):
            arr.tofile(f)
            n_tokens += arr.size
            n_stories += 2000
            if i % 100 == 0 and i:
                log(f"  {Path(src).name}: ~{n_stories:,} stories, {n_tokens / 1e6:.0f}M tokens, {time.time() - t0:.0f}s")
    tmp.replace(dest)
    return n_tokens, time.time() - t0


def build(folder, vocab=4096, sample_chars=20_000_000, workers=None, log=print):
    folder = Path(folder)
    train_txt, valid_txt = (folder / FILES[k][0] for k in ("train", "valid"))
    workers = workers or max(1, min(6, (os.cpu_count() or 2) // 2))
    text = tokenizer_sample(train_txt, sample_chars)
    log(f"training tokenizer on {len(text) / 1e6:.0f}M characters, vocab {vocab}")
    t0 = time.time()
    tok = Tokenizer.train(text, vocab)
    tok.save(folder / "tokenizer.json")
    log(f"tokenizer trained in {time.time() - t0:.0f}s, fingerprint {tok.fingerprint()}")
    results = {}
    for split, src in (("val", valid_txt), ("train", train_txt)):
        n, secs = encode_file(src, folder / f"{split}.bin", folder / "tokenizer.json", workers, log)
        chars = src.stat().st_size
        results[split] = n
        log(f"{split}: {n:,} tokens in {secs:.0f}s with {workers} workers ({chars / n:.2f} bytes per token)")
    return tok, results
