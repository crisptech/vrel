# Vrel

A small language model built from scratch by Crisp Tech.

Vrel is a transformer language model, the same basic design behind modern LLMs, written line by line in this repo
and trained from random numbers. It is not a fork, a wrapper or a fine-tune of anyone else's model. No pretrained
weights and no outside model code are used. Every learned weight comes from our own training run.

You give it the start of a story and it keeps writing: simple children's stories with characters, dialogue, a
problem and an ending.

## What Vrel is (and is not)

Vrel is a working language model, built and trained from nothing, and it is tiny: 14 to 28 million parameters,
thousands of times smaller than the models behind chat assistants. It does one thing: it continues text in the
style it learned. Vrel 0.2 and 0.3 write simple children's stories; Vrel 0.1 writes rambling 19th-century prose.
It cannot answer questions, follow instructions, hold a conversation or tell you facts, so it is not useful for
real tasks. What it is good for is showing, with real numbers, how a language model is built and how it learns,
and as a starting point for building your own.

## What is ours

| Piece | File |
|---|---|
| Tokenizer (byte-level BPE, trained on our data) | `vrel/tokenizer.py` |
| Layers: linear, embedding, RMSNorm, layer norm, SwiGLU, GELU, dropout, softmax, loss | `vrel/model.py` |
| Rotary position encoding (RoPE) | `vrel/model.py` |
| Causal self-attention, with our own memory-saving backward pass, and transformer blocks | `vrel/model.py` |
| KV cache for fast generation | `vrel/model.py`, `vrel/generate.py` |
| Learning from a bigger Vrel (distillation) | `vrel/model.py`, `vrel/train.py` |
| 8-bit weight storage | `vrel/quant.py` |
| AdamW optimizer, gradient clipping, learning-rate schedule | `vrel/optim.py` |
| Training loop, evaluation, checkpoints | `vrel/train.py` |
| Text sampling (temperature, top-k, streaming) | `vrel/generate.py` |
| Bigram baseline | `vrel/bigram.py` |
| Data pipeline (download, clean, parallel encoding) | `vrel/stories.py`, `vrel/data.py` |

PyTorch is used only as a math engine: tensors, automatic gradients and running on the GPU. Its ready-made layers,
attention, optimizers and loss functions are not used, and `tests/test_from_scratch.py` fails if any of them sneak
in. The tests do use PyTorch's versions as a reference, to prove our math gives the same answers.

## Model

| | Vrel 0.3 | Vrel 0.2 | Vrel 0.1 |
|---|---|---|---|
| Parameters | 13,964,928 | 27,795,968 | 13,891,584 |
| Layers / heads / width | 7 / 6 / 384 | 8 / 8 / 512 | 6 / 6 / 384 |
| Context | 512 tokens | 512 tokens | 256 tokens |
| Vocabulary | 4,096 tokens | 4,096 tokens | 8,192 tokens |
| Design | same as 0.2 | RMSNorm, rotary positions, SwiGLU, no biases, KV cache | GPT-2 style: layer norm, learned positions, GELU |
| Training data | TinyStories, with Vrel 0.2 as its teacher | TinyStories: 2,717,495 short stories, 552.6M tokens | 67 public-domain novels, 14.2M tokens |
| Exported size (8-bit) | 14.2 MB | 28.1 MB | 14.2 MB |
| Preset | `mini` | `stories` (default) | `small` |

## Results

Measured on held-out text: 27,630 stories Vrel never trains on (5.58M tokens). Lower is better. Perplexity is
roughly "how many words the model is torn between" when it guesses the next one.

| Model | Validation loss | Perplexity |
|---|---|---|
| Random weights (before training) | 8.436 | 4,611 |
| Bigram baseline (counts which token follows which) | 3.514 | 33.6 |
| **Vrel 0.2** | **1.278** | **3.6** |
| **Vrel 0.3**, half the size of 0.2 | **1.303** | **3.7** |

| Training run | |
|---|---|
| Hardware | NVIDIA RTX 4060 (8 GB) |
| Steps | 20,000 (batch 16 x 512 tokens) |
| Tokens seen | 163.8M (30% of the stories, so it never reads one twice) |
| Training time | 2 h 19 min (2 h 26 min including evaluation) |
| Speed | 19,574 tokens/s |
| Peak GPU memory | 3.8 GB |
| Data prep | tokenizer trained in 2 s; all 2.7M stories encoded in 102 s with 6 processes (4.03 bytes per token) |

Same prompt and seed, before and after training:

> **Step 0:** Once upon a time� bringcle Olive birds sharkung menFin� noises Lucy led led isil scream bushes sl
> Oliveix Fin fly rain cable sittingventually waffleieldield grayu shopom grabbedancenic gray charming dolls...

> **Step 20,000:** Once upon a time, there was a little boy named Tim. He had a toy motorcycle that he loved to play
> with. It was a red motorcycle, with big wheels and a shiny bell. Tim liked to pretend he was a strong motorcycle.
> One day, Tim was playing with his motorcycle when his friend Sam came over. "Hey Tim," Sam said, "I want to play
> with your motorcycle. Can I play with it too?" Tim thought about it and said, "Okay, but you have to be careful
> with it. It is very special." Sam agreed and they played with the motorcycle together.

Another one, from a prompt it was never trained to continue (seed 3):

> **Lily wanted to fly a kite, but** she could not. She felt sad. Then, she had an idea. She asked her mom to help
> her. Lily's mom said, "I will teach you how to fly a kite. You just need to try to help others." Lily was happy and
> excited. Lily and her mom practiced flying a kite. They practiced and practiced. Lily's mom was proud of her. Lily
> learned how to fly a kite.

**What it still gets wrong.** Names sometimes change partway through a story (Lily becomes Mia), and some sentences
do not quite make sense ("The dog put the box under the box"). It only knows the small world of children's stories.

**It writes new stories, not copies.** Across 12 stories (4 prompts, 3 seeds), 10.7% of its 12-word runs appear word
for word in the training data. Real held-out stories it never saw score 9.3% on the same check, because these
stories share a lot of stock phrases ("Once upon a time, there was a little girl named..."). For 8-word runs it is
44% against 26%: Vrel leans on those stock phrases a bit more than the real stories do.

**Generation speed** (tokens per second, one story at a time, median of 3 runs of 400 tokens):

| | GPU (RTX 4060) | CPU (4 threads) |
|---|---|---|
| Vrel 0.1 | 196.8 | 41.9 |
| Vrel 0.2 without KV cache | 135.3 | 24.3 |
| **Vrel 0.2 with KV cache** | **139.1** | **118.9** |

The KV cache makes Vrel 0.2 4.9x faster on a CPU. On the GPU each step is limited by fixed overhead rather than
math, so the cache barely changes it there.

![The Vrel training dashboard after the v0.2.0 run](docs/dashboard.jpg)

### Download a trained model

The trained weights are not stored in this repo, but every version is ready to download (8-bit, 13 to 26 MB):

- [GitHub releases](https://github.com/crisptech/vrel/releases): `vrel-0.3.0.zip`, `vrel-0.2.0.zip`, `vrel-0.1.0.zip`
- [Hugging Face](https://huggingface.co/crisptechdev/vrel): one folder per version

Each download is a self-contained folder that [Lyss](https://github.com/crisptech/lyss) runs as is: unzip it into
Lyss's models folder and type `lyss`. To train your own copy instead, follow Usage below (about 2.5 hours per
model on an RTX 4060).

## Vrel 0.3: half the size, nearly the same

Vrel 0.3 has half of Vrel 0.2's numbers (14.0M instead of 27.8M) and writes stories almost as well. It reads the
same stories as 0.2, but it also learns from 0.2 itself. For every word, 0.2 does not just say "the next word was
*dog*". It says "*dog* most likely, *cat* close behind, *car* unlikely", which teaches far more per round than the
right answer alone. This is called distillation. The teacher is our own model, so Vrel 0.3 is still 100% ours.

The teacher is what makes the small size work. The same 14M model trained for 2,000 rounds reached perplexity 6.0
on the stories alone and 5.4 with 0.2 as its teacher.

Vrel 0.3 against 0.2, measured on the same machine in the same run:

| | Vrel 0.3 | Vrel 0.2 |
|---|---|---|
| Validation loss (27,630 held-out stories) | 1.303 (perplexity 3.7) | 1.278 (perplexity 3.6) |
| Exported folder, 8-bit | 14.2 MB | 28.1 MB |
| Generation speed, GPU (RTX 4060) | 148.2 tokens/s | 139.0 tokens/s |
| Generation speed, CPU (4 threads) | 169.8 tokens/s | 125.9 tokens/s |
| Stray closing quotes (8 prompts, 10 seeds) | 0 of 80 | 1 of 80 |
| 12-word runs found word for word in training data | 8.7% | 9.3% |
| 8-word runs found word for word in training data | 27.3% | 34.7% |
| Training | 2 h 13 min at 20,567 tokens/s, 3.2 GB GPU memory | 2 h 19 min at 19,574 tokens/s, 3.8 GB |

Speed is the median of 3 runs of 400 tokens, one story at a time, with the KV cache. Real held-out stories score
9.3% on the 12-word check, so neither model copies more than real stories share with each other.

A Vrel 0.3 story (seed 3):

> **The dog found a box in the park.** He wanted to see what was inside. He barked and ran around the box, trying to
> open it. But he couldn't get it out. Then, he saw a ball. He wanted to play with it. He tried to kick it with his
> feet, but the ball was too big. He tried again, but still couldn't reach. The dog kept trying and eventually he
> got the ball. He was very happy! Now he could play with his new ball.

It makes the same kinds of mistakes as 0.2, slightly more often: a sentence that does not follow ("They went home
and Tom played with his friends, and his knee did not heal anymore"), or a mom who calls her daughter "the best
sister ever".

To train it, train Vrel 0.2 first (it is the teacher), then Vrel 0.3 with the `mini` preset:

```powershell
python -m vrel train
python -m vrel train --preset mini   # about 2.3 hours on an RTX 4060
python -m vrel generate --preset mini --prompt "Once upon a time"
```

### Vrel 0.1

The first version read 67 public-domain novels. It reached a validation loss of 3.637 (perplexity 38.0) against
4.916 (136.5) for the bigram baseline, after 40 minutes of training. It learned spelling, punctuation and each
author's characters, but not to make sense for more than a sentence or two, so 0.2 switched to simpler stories and a
bigger, more modern design. It can still be trained with `--preset small`.

## Requirements

- Python 3.10 or newer
- PyTorch 2.6 or newer (a CUDA build for GPU training) and NumPy: `pip install -r requirements.txt`
- An NVIDIA GPU is strongly recommended for training. Generation works on CPU.
- About 4 GB of free disk space for the story data (2.2 GB download plus the encoded copy).

## Usage

Run these from the repo folder.

```powershell
python -m vrel stories --download   # download the stories, train the tokenizer, encode everything
python -m vrel bigram               # score the simple baseline
python -m vrel train                # train Vrel (about 2.5 hours on an RTX 4060)
python -m vrel generate --prompt "Once upon a time"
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

### Presets

Every command takes `--preset` to pick which model it works on:

- `stories` (default): Vrel 0.2 on TinyStories (the teacher for Vrel 0.3).
- `mini`: Vrel 0.3, half the size of 0.2, learning from the trained `stories` model.
- `small`: Vrel 0.1 on the public-domain books. Get the data with `python -m vrel prepare`, then
  `python -m vrel tokenizer`.
- `stories-tiny` and `tiny`: very small versions for a quick test (200 steps, under a minute). They save to their
  own folder under `checkpoints/`, so they never overwrite a real model.

`prepare` tries gutenberg.org first and falls back to Project Gutenberg's official mirrors (mirrors.xmission.com,
then aleph.pglaf.org) if the main site fails. Downloads resume if they get cut off, for both the books and the
stories.

Useful options:

- `stories --vocab 4096 --workers 6`: tokenizer size and how many processes encode the stories.
- `train --resume`: continue from the preset's `last.pt`.
- `train --teacher <checkpoint> --distill 0.5`: also learn from a trained Vrel's guesses. `--distill` is how much
  of the lesson comes from the teacher (0 to 1); `--teacher none` trains on the text alone. The teacher must use the
  same tokenizer.
- `train --name <name>`: save the run under `runs/<name>` and `checkpoints/<name>`, so a trial never overwrites a
  preset's model.
- `generate --temperature 0.8 --top-k 50 --max-tokens 200 --seed 1`: lower temperature is safer, higher is wilder;
  the same seed and prompt always give the same text.
- `stats`: show what is inside a checkpoint.
- `export`: write `models/vrel-<model version>/` (for example `models/vrel-0.3.0/` with `--preset mini`), a
  self-contained folder (code, weights, tokenizer, `model.json`) that other apps can load. Each export is labeled
  with its model's own version, whichever version of this code exports it. Weights are stored as 8-bit numbers, a quarter
  of the size: on Vrel 0.2 the validation loss went from 1.2779 to 1.2780, and on Vrel 0.3 from 1.3034 to 1.3035.
  `--format float32` keeps the full size.

Run `python -m vrel <command> --help` for every option.

## Tests

```powershell
python -m pytest -q
```

## License

MIT, see `LICENSE`.

Vrel 0.2 is trained on TinyStories (Ronen Eldan and Yuanzhi Li, 2023, "TinyStories: How Small Can Language Models
Be and Still Speak Coherent English?"), released under CDLA-Sharing-1.0. The stories were written by GPT-4; Vrel learns only from the text, never from
another model's weights. The stories are not included in this repo;
`python -m vrel stories --download` fetches them. Vrel 0.1's training books are public domain in the US.
