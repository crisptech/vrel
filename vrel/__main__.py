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

BOOKS = {"data": DATA, "ckpt": ROOT / "checkpoints", "steps": 6000, "batch": 32, "lr": 6e-4, "warmup": 200,
         "eval_every": 250, "prompt": "It was a dark and stormy night",
         "dataset": "67 public-domain novels", "trained_on": "public-domain books from Project Gutenberg",
         "model_version": "0.1.0"}
STORIES = {"data": DATA / "stories", "ckpt": ROOT / "checkpoints" / "stories", "steps": 20000, "batch": 16,
           "lr": 8e-4, "warmup": 500, "eval_every": 500, "prompt": "Once upon a time",
           "dataset": "2.7 million short stories",
           "trained_on": "TinyStories: short, simple stories written by GPT-4 (CDLA-Sharing-1.0)",
           "model_version": "0.2.0"}
# What each preset trains on and how, and which Vrel it makes. The model shapes themselves live in model.PRESETS.
RUNS = {
    "small": BOOKS,
    # Quick tests save to their own folder so they never overwrite a real model.
    "tiny": {**BOOKS, "ckpt": ROOT / "checkpoints" / "tiny", "steps": 200, "eval_every": 50,
             "model_version": "0.1.0-tiny"},
    "stories": STORIES,
    "stories-tiny": {**STORIES, "ckpt": ROOT / "checkpoints" / "stories-tiny", "steps": 200, "eval_every": 50,
                     "model_version": "0.2.0-tiny"},
    # Vrel 0.3: half the size of "stories", learning from the trained "stories" model as well as from the text.
    "mini": {**STORIES, "ckpt": ROOT / "checkpoints" / "mini", "teacher": ROOT / "checkpoints" / "stories" / "vrel.pt",
             "distill": 0.5, "model_version": "0.3.0"},
}
DEFAULT = "stories"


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


def cmd_stories(a):
    from . import stories

    folder = STORIES["data"]
    missing = [n for n, size in stories.FILES.values()
               if not (folder / n).exists() or (folder / n).stat().st_size != size]
    if missing:
        if not a.download:
            sys.exit(f"missing {', '.join(missing)} in {folder}. Run again with --download to fetch them "
                     "(about 2.25 GB from huggingface.co).")
        stories.download(folder)
    stories.build(folder, vocab=a.vocab, sample_chars=a.sample_chars, workers=a.workers)


def cmd_bigram(a):
    from .bigram import bigram_loss
    from .data import load_bin
    from .tokenizer import Tokenizer

    d = RUNS[a.preset]["data"]
    tok = Tokenizer.load(d / "tokenizer.json")
    loss = bigram_loss(load_bin(d / "train.bin"), load_bin(d / "val.bin"), tok.vocab_size)
    (d / "bigram.json").write_text(json.dumps({"bigram_val_loss": loss, "perplexity": math.exp(loss)}))
    print(json.dumps({"bigram_val_loss": round(loss, 4), "perplexity": round(math.exp(loss), 1)}))


def cmd_train(a):
    from .train import train

    r = RUNS[a.preset]
    name = a.name or a.preset
    out_dir = r["ckpt"] if not a.name else ROOT / "checkpoints" / a.name
    teacher = None if a.teacher == "none" else (a.teacher or r.get("teacher"))
    if teacher and not Path(teacher).exists():
        sys.exit(f"teacher checkpoint {teacher} not found. Train it first, or pass --teacher none.")
    summary = train(data_dir=r["data"], out_dir=out_dir, run_dir=ROOT / "runs" / name, preset=a.preset,
                    steps=a.steps or r["steps"], batch_size=a.batch_size or r["batch"], lr=a.lr or r["lr"],
                    min_lr=(a.lr or r["lr"]) / 10, warmup=r["warmup"], eval_every=a.eval_every or r["eval_every"],
                    resume=a.resume, prompt=r["prompt"],
                    about={"dataset": r["dataset"], "trained_on": r["trained_on"]}, teacher=teacher,
                    distill=r.get("distill", 0.5) if a.distill is None else a.distill)
    print(json.dumps(summary, indent=2))


def _paths(a):
    r = RUNS[a.preset]
    return Path(a.checkpoint or r["ckpt"] / "vrel.pt"), Path(a.tokenizer or r["data"] / "tokenizer.json")


def cmd_generate(a):
    from .generate import Runner

    ckpt, tok = _paths(a)
    r = Runner(ckpt, tok)
    sys.stdout.write(a.prompt)
    sys.stdout.flush()

    def show(piece):
        sys.stdout.write(piece)
        sys.stdout.flush()

    r.generate(a.prompt, a.max_tokens, a.temperature, a.top_k, a.seed, on_token=show)
    print()


def cmd_stats(a):
    import torch

    ckpt, _ = _paths(a)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    params = sum(t.numel() for t in ck["model"].values() if t.dtype.is_floating_point)
    print(json.dumps({"config": ck["config"], "step": ck["step"], "params": params,
                      "tokenizer": ck["tokenizer"], "summary": ck.get("extra", {})}, indent=2))


def export_dir(preset):
    """models/vrel-<the model's own version>, so exports of different models never overwrite each other."""
    return ROOT / "models" / f"vrel-{RUNS[preset]['model_version']}"


def cmd_export(a):
    import torch

    ckpt, tok = _paths(a)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    out = Path(a.out or export_dir(a.preset))
    if out.exists():
        shutil.rmtree(out)
    (out / "vrel").mkdir(parents=True)
    for src in (ROOT / "vrel").glob("*.py"):  # self-contained: the code travels with the weights
        shutil.copy2(src, out / "vrel" / src.name)
    keep = {k: ck[k] for k in ("config", "step", "val_loss", "tokenizer", "extra")}
    if a.format == "int8":
        from .quant import quantize

        keep["model_int8"] = quantize(ck["model"])
    else:
        keep["model"] = ck["model"]
    torch.save(keep, out / "vrel.pt")
    shutil.copy2(tok, out / "tokenizer.json")
    extra = ck.get("extra", {})
    manifest = {
        "name": "Vrel",
        "version": RUNS[a.preset]["model_version"],  # the model's version, not this code's
        "kind": "text-generator",
        "entry": "vrel.generate:load",
        "weights": "vrel.pt",
        "tokenizer": "tokenizer.json",
        "params": extra.get("params"),
        "context": ck["config"]["context"],
        "val_loss": round(extra.get("val_loss", ck["val_loss"]), 4),
        "trained_on": extra.get("trained_on", RUNS[a.preset]["trained_on"]),
    }
    (out / "model.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"exported to {out} ({size / 1e6:.1f} MB)")


def cmd_watch(a):
    from .watch import serve

    r = RUNS[a.preset]
    serve(ROOT / "runs" / a.preset, r["ckpt"], r["data"], port=a.port, steps=a.steps or r["steps"])


def main(argv=None):
    p = argparse.ArgumentParser(prog="vrel", description="Vrel: a small language model built from scratch.")
    p.add_argument("--version", action="version", version=f"vrel {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    presets = list(RUNS)

    s = sub.add_parser("stories", help="build the TinyStories training data (tokenizer and token files)")
    s.add_argument("--download", action="store_true", help="download missing files (about 2.25 GB)")
    s.add_argument("--vocab", type=int, default=4096, help="vocabulary size")
    s.add_argument("--sample-chars", type=int, default=20_000_000, help="characters to learn the tokenizer from")
    s.add_argument("--workers", type=int, default=None, help="encoding processes (default: half your CPU, max 6)")
    s.set_defaults(fn=cmd_stories)

    s = sub.add_parser("prepare", help="download and clean the 0.1 training books")
    s.add_argument("--books", default=DATA / "books.txt", help="file with one Gutenberg book ID per line")
    s.add_argument("--delay", type=float, default=2.0, help="seconds to wait between downloads")
    s.add_argument("--timeout", type=float, default=60.0, help="seconds to wait on a stalled download")
    s.add_argument("--mirror-only", action="store_true",
                   help="skip gutenberg.org and use only its official mirrors "
                        "(by default the mirrors are fallbacks)")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("tokenizer", help="train the tokenizer and encode the 0.1 books into token files")
    s.add_argument("--vocab", type=int, default=8192, help="vocabulary size")
    s.add_argument("--sample-chars", type=int, default=5_000_000, help="characters of text to learn merges from")
    s.set_defaults(fn=cmd_tokenizer)

    s = sub.add_parser("bigram", help="score the bigram baseline on the validation set")
    s.add_argument("--preset", choices=presets, default=DEFAULT, help="which dataset")
    s.set_defaults(fn=cmd_bigram)

    s = sub.add_parser("train", help="train Vrel")
    s.add_argument("--preset", choices=presets, default=DEFAULT,
                   help="stories (Vrel 0.2, default), mini (Vrel 0.3: half the size, learns from 0.2), small (Vrel 0.1 books), "
                        "or a -tiny version for a quick test")
    s.add_argument("--steps", type=int, default=None, help="training rounds (default depends on the preset)")
    s.add_argument("--batch-size", type=int, default=None)
    s.add_argument("--lr", type=float, default=None, help="peak learning rate")
    s.add_argument("--eval-every", type=int, default=None)
    s.add_argument("--resume", action="store_true", help="continue from the preset's last.pt")
    s.add_argument("--teacher", default=None,
                   help="checkpoint to learn from as well as the text (mini learns from Vrel 0.2); 'none' to skip")
    s.add_argument("--distill", type=float, default=None, help="share of the loss from the teacher, 0 to 1 (default 0.5)")
    s.add_argument("--name", default=None, help="save under runs/NAME and checkpoints/NAME instead of the preset's folders")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("watch", help="live training dashboard in your browser")
    s.add_argument("--port", type=int, default=8777)
    s.add_argument("--preset", choices=presets, default=DEFAULT, help="which run to watch")
    s.add_argument("--steps", type=int, default=None, help="total rounds, if the run did not record it")
    s.set_defaults(fn=cmd_watch)

    for name, fn, hlp in (("generate", cmd_generate, "write text from a prompt"),
                          ("stats", cmd_stats, "show what is inside a checkpoint"),
                          ("export", cmd_export, "package the model so other apps can load it")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--preset", choices=presets, default=DEFAULT, help="which trained model")
        s.add_argument("--checkpoint", default=None, help="checkpoint file (default: the preset's vrel.pt)")
        s.add_argument("--tokenizer", default=None, help="tokenizer file (default: the preset's)")
        if name == "generate":
            s.add_argument("--prompt", default="", help="text for Vrel to continue")
            s.add_argument("--max-tokens", type=int, default=200)
            s.add_argument("--temperature", type=float, default=0.8, help="0 = always pick the likeliest token")
            s.add_argument("--top-k", type=int, default=50, help="only sample from the k likeliest tokens")
            s.add_argument("--seed", type=int, default=None, help="same seed + prompt = same text")
        if name == "export":
            s.add_argument("--out", default=None, help="output folder (default models/vrel-<model version>, such as models/vrel-0.3.0)")
            s.add_argument("--format", choices=("int8", "float32"), default="int8",
                           help="int8 (default) is a quarter of the size with the same quality")
        s.set_defaults(fn=fn)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
