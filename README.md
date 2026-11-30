# Vrel

A small language model built from scratch by Crisp Tech.

Vrel is a transformer language model, the same basic design behind modern LLMs, written line by line in this repo
and trained from random numbers. It is not a fork, a wrapper or a fine-tune of anyone else's model. No pretrained
weights and no outside model code are used. Every learned weight comes from our own training run.

You give it the start of some text and it keeps writing, in the style of the 19th-century novels it learned from.

## What is ours

| Piece | File |
|---|---|
| Tokenizer (byte-level BPE, trained on our data) | `vrel/tokenizer.py` |
| Layers: linear, embedding, layer norm, GELU, dropout, softmax, loss | `vrel/model.py` |
| Causal self-attention and transformer blocks | `vrel/model.py` |
| AdamW optimizer, gradient clipping, learning-rate schedule | `vrel/optim.py` |
| Training loop, evaluation, checkpoints | `vrel/train.py` |
| Text sampling (temperature, top-k, streaming) | `vrel/generate.py` |
| Bigram baseline | `vrel/bigram.py` |

PyTorch is used only as a math engine: tensors, automatic gradients and running on the GPU. Its ready-made layers,
attention, optimizers and loss functions are not used, and `tests/test_from_scratch.py` fails if any of them sneak
in. The tests do use PyTorch's versions as a reference, to prove our math gives the same answers.

## Model

| | |
|---|---|
| Parameters | 13,891,584 |
| Layers / heads / width | 6 / 6 / 384 |
| Context | 256 tokens |
| Vocabulary | 8,192 tokens |
| Training data | 67 public-domain novels from Project Gutenberg (`data/books.txt`): 50.8M characters, 14.2M tokens |

## Results (v0.1.0)

Measured on held-out text: the last 5% of every book, which Vrel never trains on (705,769 tokens). Lower is better.
Perplexity is roughly "how many words the model is torn between" when it guesses the next one.

| Model | Validation loss | Perplexity |
|---|---|---|
| Random weights (before training) | 9.080 | 8,776 |
| Bigram baseline (counts which token follows which) | 4.916 | 136.5 |
| **Vrel v0.1.0** | **3.637** | **38.0** |

| Training run | |
|---|---|
| Hardware | NVIDIA RTX 4060 (8 GB) |
| Steps | 6,000 (batch 32 x 256 tokens) |
| Tokens seen | 49.2M (about 3.6 passes over the books) |
| Training time | 40.1 min (42.3 min including evaluation) |
| Speed | 20,422 tokens/s |
| Peak GPU memory | 5.2 GB |
| Tokenizer | trained in 3 s, encodes the books in 6 s, 3.73 bytes per token, exact round-trip on 67/67 books |

**It writes new text, not copies.** Across 8 prompts (150 tokens each), only 2 of 792 eight-word runs (0.3%) appear
word for word anywhere in the training books.

Same prompt and seed, before and after training:

> **Step 0:** It was a dark and stormy night god sal attachedth log knocked..His~ waters delicateceive running
> familiarboth woodenickenickenagues stri sick disappBecause them!_ turncheragnan hop growing wedding...

> **Step 6,000:** It was a dark and stormy night, and I never had it. I began pooled about everybody's time, and was
> never so very unpoped. 'My dear Copperfield,' said Mr. Micawber, 'I don't know of the conclusion, but it hadn't been
> a nightmate, I think I could have never thought it, that I was so well aware of it before.'

It has learned spelling, punctuation, dialogue and each author's characters. It has not learned to stay on topic or
make sense for more than a sentence or two: that takes far more parameters and data.

![The Vrel training dashboard after the v0.1.0 run](docs/dashboard.jpg)

The trained weights are not stored in this repo. Run the steps under Usage to train your own copy (about 45 minutes
on an RTX 4060).

## Requirements

- Python 3.10 or newer
- PyTorch 2.6 or newer (a CUDA build for GPU training) and NumPy: `pip install -r requirements.txt`
- An NVIDIA GPU is strongly recommended for training. Generation works on CPU.

## Usage

Run these from the repo folder.

```powershell
python -m vrel prepare      # download and clean the books
python -m vrel tokenizer    # train the tokenizer, encode the books
python -m vrel bigram       # score the simple baseline
python -m vrel train        # train Vrel
python -m vrel generate --prompt "It was a dark and stormy night"
```

### Watch it learn

While `train` runs, start the live dashboard in a second terminal and open http://127.0.0.1:8777:

```powershell
python -m vrel watch
```

It is written for people new to machine learning. It explains in plain words how Vrel learns, shows how many words
Vrel is "torn between" when it guesses the next one (fewer is smarter) against random guessing and a simple word-pair
method, shows progress and time left, and puts what Vrel wrote at round 0 next to what it writes now. The writing
sample runs on the CPU, so it does not slow training. It updates every 3 seconds and needs nothing beyond Python. Use
`--port` if 8777 is taken.

`prepare` tries gutenberg.org first and falls back to Project Gutenberg's official mirrors (mirrors.xmission.com,
then aleph.pglaf.org) if the main site fails. It waits 2 seconds between requests, resumes downloads that get cut off,
skips books it already has, and stops asking a server after 3 failures in a row. Use `--mirror-only` to skip the main
site, `--timeout` for slow connections.

Useful options:

- `train --preset tiny --steps 200`: a quick smoke run in under a minute.
- `train --resume`: continue from `checkpoints/last.pt`.
- `generate --temperature 0.8 --top-k 50 --max-tokens 200 --seed 1`: lower temperature is safer, higher is wilder;
  the same seed and prompt always give the same text.
- `stats`: show what is inside a checkpoint.
- `export`: write `models/vrel-<version>/`, a self-contained folder (code, weights, tokenizer, `model.json`) that
  other apps can load.

Run `python -m vrel <command> --help` for every option.

## Tests

```powershell
python -m pytest -q
```

## License

MIT, see `LICENSE`. The training books are public domain in the US; the downloaded text is not included in this
repo.
