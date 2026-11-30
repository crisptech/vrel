"""Command line: python -m vrel <command>"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

from . import __version__

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def cmd_prepare(a):
    from .data import HOST, MIRRORS, clean_all, fetch, read_book_ids

    ids = read_book_ids(a.books)
    hosts = MIRRORS if a.mirror_only else (HOST,) + MIRRORS
    print(f"fetching {len(ids)} books from {' then '.join(hosts)} into {DATA / 'raw'} "
          "(already-downloaded books are skipped)")
    if not fetch(ids, DATA / "raw", delay=a.delay, hosts=hosts, timeout=a.timeout):
        sys.exit("download stopped early; run the same command again later (finished books are kept)")
    print("cleaning")
    clean_all(DATA / "raw", DATA / "clean")


def cmd_tokenizer(a):
    from .data import build_bins, tokenizer_sample
    from .tokenizer import Tokenizer

    text = tokenizer_sample(DATA / "clean", a.sample_chars)
    print(f"training tokenizer on {len(text) / 1e6:.1f}M characters, vocab {a.vocab}")
    t0 = time.time()
    tok = Tokenizer.train(text, a.vocab, verbose=True)
    tok.save(DATA / "tokenizer.json")
    print(f"tokenizer trained in {time.time() - t0:.0f}s, fingerprint {tok.fingerprint()}")
    t0 = time.time()
    n_train, n_val = build_bins(DATA / "clean", tok, DATA, log=lambda s: None)
    chars = sum(p.stat().st_size for p in (DATA / "clean").glob("*.txt"))
    print(f"encoded in {time.time() - t0:.0f}s: {n_train:,} train + {n_val:,} val tokens "
          f"({chars / (n_train + n_val):.2f} bytes per token)")


def cmd_bigram(a):
    from .bigram import bigram_loss
    from .data import load_bin
    from .tokenizer import Tokenizer

    tok = Tokenizer.load(DATA / "tokenizer.json")
    loss = bigram_loss(load_bin(DATA / "train.bin"), load_bin(DATA / "val.bin"), tok.vocab_size)
    print(json.dumps({"bigram_val_loss": round(loss, 4), "perplexity": round(math.exp(loss), 1)}))


def cmd_train(a):
    from .train import train

    summary = train(data_dir=DATA, out_dir=ROOT / "checkpoints", run_dir=ROOT / "runs" / a.preset,
                    preset=a.preset, steps=a.steps, batch_size=a.batch_size, lr=a.lr,
                    eval_every=a.eval_every, resume=a.resume)
    print(json.dumps(summary, indent=2))


def cmd_generate(a):
    from .generate import Runner

    r = Runner(a.checkpoint, a.tokenizer)
    sys.stdout.write(a.prompt)
    sys.stdout.flush()

    def show(piece):
        sys.stdout.write(piece)
        sys.stdout.flush()

    r.generate(a.prompt, a.max_tokens, a.temperature, a.top_k, a.seed, on_token=show)
    print()


def cmd_stats(a):
    import torch

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    params = sum(t.numel() for t in ck["model"].values() if t.dtype.is_floating_point)
    print(json.dumps({"config": ck["config"], "step": ck["step"], "params": params,
                      "tokenizer": ck["tokenizer"], "summary": ck.get("extra", {})}, indent=2))


def cmd_export(a):
    import torch

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    out = Path(a.out or ROOT / "models" / f"vrel-{__version__}")
    if out.exists():
        shutil.rmtree(out)
    (out / "vrel").mkdir(parents=True)
    for src in (ROOT / "vrel").glob("*.py"):  # self-contained: the code travels with the weights
        shutil.copy2(src, out / "vrel" / src.name)
    torch.save({k: ck[k] for k in ("model", "config", "step", "val_loss", "tokenizer", "extra")}, out / "vrel.pt")
    shutil.copy2(a.tokenizer, out / "tokenizer.json")
    extra = ck.get("extra", {})
    manifest = {
        "name": "Vrel",
        "version": __version__,
        "kind": "text-generator",
        "entry": "vrel.generate:load",
        "weights": "vrel.pt",
        "tokenizer": "tokenizer.json",
        "params": extra.get("params"),
        "context": ck["config"]["context"],
        "val_loss": round(extra.get("val_loss", ck["val_loss"]), 4),
        "trained_on": "public-domain books from Project Gutenberg",
    }
    (out / "model.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"exported to {out} ({size / 1e6:.1f} MB)")


def cmd_watch(a):
    from .watch import serve

    serve(ROOT, port=a.port, preset=a.preset, steps=a.steps)


def main(argv=None):
    p = argparse.ArgumentParser(prog="vrel", description="Vrel: a small language model built from scratch.")
    p.add_argument("--version", action="version", version=f"vrel {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="download and clean the training books")
    s.add_argument("--books", default=DATA / "books.txt", help="file with one Gutenberg book ID per line")
    s.add_argument("--delay", type=float, default=2.0, help="seconds to wait between downloads")
    s.add_argument("--timeout", type=float, default=60.0, help="seconds to wait on a stalled download")
    s.add_argument("--mirror-only", action="store_true",
                   help="skip gutenberg.org and use only its official mirrors "
                        "(by default the mirrors are fallbacks)")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("tokenizer", help="train the tokenizer and encode the books into token files")
    s.add_argument("--vocab", type=int, default=8192, help="vocabulary size")
    s.add_argument("--sample-chars", type=int, default=5_000_000, help="characters of text to learn merges from")
    s.set_defaults(fn=cmd_tokenizer)

    s = sub.add_parser("bigram", help="score the bigram baseline on the validation set")
    s.set_defaults(fn=cmd_bigram)

    s = sub.add_parser("train", help="train Vrel")
    s.add_argument("--preset", choices=["small", "tiny"], default="small", help="model size")
    s.add_argument("--steps", type=int, default=6000)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--lr", type=float, default=6e-4, help="peak learning rate")
    s.add_argument("--eval-every", type=int, default=250)
    s.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pt")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("watch", help="live training dashboard in your browser")
    s.add_argument("--port", type=int, default=8777)
    s.add_argument("--preset", choices=["small", "tiny"], default="small", help="which run to watch")
    s.add_argument("--steps", type=int, default=6000, help="total steps of the run, for the progress bar")
    s.set_defaults(fn=cmd_watch)

    for name, fn, hlp in (("generate", cmd_generate, "write text from a prompt"),
                          ("stats", cmd_stats, "show what is inside a checkpoint"),
                          ("export", cmd_export, "package the model so other apps can load it")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--checkpoint", default=ROOT / "checkpoints" / "vrel.pt")
        s.add_argument("--tokenizer", default=DATA / "tokenizer.json")
        if name == "generate":
            s.add_argument("--prompt", default="", help="text for Vrel to continue")
            s.add_argument("--max-tokens", type=int, default=200)
            s.add_argument("--temperature", type=float, default=0.8, help="0 = always pick the likeliest token")
            s.add_argument("--top-k", type=int, default=50, help="only sample from the k likeliest tokens")
            s.add_argument("--seed", type=int, default=None, help="same seed + prompt = same text")
        if name == "export":
            s.add_argument("--out", default=None, help="output folder (default models/vrel-<version>)")
        s.set_defaults(fn=fn)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
