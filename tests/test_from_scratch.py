"""Enforces the project rule: Vrel's own code uses PyTorch only for basic tensor math.

No ready-made layers, attention, optimizers, tokenizers or model libraries.
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "vrel"

BANNED = [
    r"nn\.Transformer", r"nn\.MultiheadAttention", r"scaled_dot_product_attention", r"nn\.LayerNorm",
    r"nn\.Embedding", r"nn\.Linear", r"nn\.GELU", r"nn\.Dropout", r"nn\.CrossEntropyLoss",
    r"torch\.optim", r"clip_grad_norm_", r"torch\.nn\.functional", r"\bF\.", r"torch\.softmax",
    r"\.softmax\(", r"layer_norm", r"cross_entropy\(.*reduction", r"import transformers",
    r"from transformers", r"tiktoken", r"sentencepiece", r"tokenizers", r"huggingface_hub",
    r"^\s*(import|from)\s+datasets\b", r"from_pretrained",
]


def test_no_borrowed_building_blocks():
    hits = []
    for path in SRC.glob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            for pat in BANNED:
                if re.search(pat, code):
                    hits.append(f"{path.name}:{n}: {pat}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_banned_list_actually_catches_things():
    def caught(line):
        return any(re.search(p, line) for p in BANNED)

    assert caught("self.fc = nn.Linear(3, 4)")
    assert caught("opt = torch.optim.AdamW(params)")
    assert caught("from huggingface_hub import hf_hub_download")
    assert caught("from datasets import load_dataset")
    assert caught("model = AutoModel.from_pretrained('gpt2')")
    assert not caught('BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"')
