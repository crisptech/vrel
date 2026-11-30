# Changelog

## Unreleased

## 0.2.0 - 2026-11-29

Vrel now writes stories that make sense.

- Vrel 0.2 is trained on TinyStories (2.7 million short stories, CDLA-Sharing-1.0) instead of 19th-century novels. It writes simple stories with named characters, dialogue, a problem and an ending.
- Results on 27,630 held-out stories: validation loss 1.278 (perplexity 3.6), against 3.514 (33.6) for the bigram baseline and 8.436 (4,611) for random weights. 27.8M parameters, trained in 2 h 19 min on an RTX 4060 at 19,574 tokens/s, using 3.8 GB of GPU memory.
- New, more modern design, still written from scratch: RMSNorm, rotary positions, SwiGLU and no biases, with a 512-token context (up from 256).
- Our own attention backward pass recomputes what it needs instead of storing it, cutting training memory from 9.4 GB to 3.8 GB and making training 34x faster (578 to 19,694 tokens/s) at this size.
- KV cache: generation is 4.9x faster on CPU (24.3 to 118.9 tokens/s). On the GPU it is about the same (135.3 to 139.1 tokens/s).
- `python -m vrel stories --download` downloads the stories (resumable), trains a 4,096-token tokenizer and encodes all 552.6M tokens in about 2 minutes using several processes.
- Every command takes `--preset`. **Breaking:** the default is now `stories` (Vrel 0.2). Use `--preset small` for the 0.1 book model.
- The dashboard describes whichever run it is watching (dataset, size, rounds, prompt): `python -m vrel watch --preset stories`.
- Fixed: the quick test presets (`tiny`, `stories-tiny`) saved over the real model's checkpoint. They now save to their own folder.
- `export` takes `trained_on` in `model.json` from the checkpoint, so each exported model names its own training data instead of always saying "books".
- Released under the Crisp Tech name.

## 0.1.0 - 2026-11-29

First release.

- Vrel, a small transformer language model built from scratch: our own tokenizer, layers, attention, optimizer, training loop and sampler. No pretrained weights, no borrowed model code.
- Results on held-out text: validation loss 3.637 (perplexity 38.0), against 4.916 (136.5) for the bigram baseline and 9.080 (8,776) for random weights. 13.9M parameters, trained in 40 minutes on an RTX 4060 at 20,422 tokens/s. Only 0.3% of its 8-word phrases appear word for word in the training books.
- `python -m vrel prepare` downloads and cleans 67 public-domain novels from Project Gutenberg, falling back to official Project Gutenberg mirrors when gutenberg.org is down, and resuming downloads that get cut off.
- `python -m vrel tokenizer` trains an 8,192-token byte-level BPE tokenizer and encodes the books.
- `python -m vrel bigram` scores a simple counting baseline for comparison.
- `python -m vrel train` trains the model on your GPU (or CPU), with checkpoints and resume.
- `python -m vrel generate` writes text from a prompt, streamed as it is produced.
- `python -m vrel watch` opens a live, beginner-friendly dashboard at http://127.0.0.1:8777: how Vrel learns in plain words, how unsure it is round by round, progress, and what it wrote at the start next to what it writes now.
- `python -m vrel stats` and `python -m vrel export` inspect a checkpoint and package it in a self-contained folder that other apps can load.
