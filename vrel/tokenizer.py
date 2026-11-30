"""Vrel's tokenizer: byte-level byte pair encoding (BPE), written from scratch.

Text is first split into rough word-like chunks, then each chunk is turned into
UTF-8 bytes (256 base tokens). Training repeatedly finds the most frequent
adjacent pair of tokens and merges it into a new token, until the vocabulary
reaches the requested size. Because everything starts from raw bytes, any
string can be encoded and decoded back exactly.
"""

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict

# Splits text into chunks that merges are not allowed to cross: contractions,
# words (with one optional leading space), numbers, punctuation runs, whitespace.
# Every character of the input lands in exactly one chunk.
SPLIT = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

EOT = "<|endoftext|>"  # marks the boundary between two separate documents
FORMAT = "vrel-bpe-1"


def _merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    out = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.eot_id = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
        self._cache = {}

    # ---------------------------------------------------------------- training
    @classmethod
    def train(cls, text, vocab_size=8192, verbose=False):
        """Learn merges from `text` until the vocabulary has `vocab_size` entries."""
        n_merges = vocab_size - 256 - 1  # 256 bytes + merges + 1 special token
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 257")
        counts = Counter(SPLIT.findall(text.replace(EOT, "")))
        words = [list(w.encode("utf-8")) for w in counts]
        freqs = list(counts.values())

        pair_counts = defaultdict(int)
        where = defaultdict(set)  # pair -> indices of words that contain it
        for wi, w in enumerate(words):
            f = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(wi)

        # Max-heap of (count, pair). Entries go stale as counts change; a stale
        # entry is skipped when popped because a fresh one was pushed on change.
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges = []
        while len(merges) < n_merges and heap:
            negc, p = heapq.heappop(heap)
            c = pair_counts.get(p, 0)
            if c <= 0 or c != -negc:
                continue
            new_id = 256 + len(merges)
            merges.append(p)
            touched = set()
            for wi in where.pop(p, ()):
                w = words[wi]
                f = freqs[wi]
                for q in zip(w, w[1:]):
                    pair_counts[q] -= f
                    touched.add(q)
                nw = _merge(w, p, new_id)
                for q in zip(nw, nw[1:]):
                    pair_counts[q] += f
                    where[q].add(wi)
                    touched.add(q)
                words[wi] = nw
            for q in touched:
                cq = pair_counts[q]
                if cq > 0:
                    heapq.heappush(heap, (-cq, q))
                else:
                    pair_counts.pop(q, None)
            if verbose and len(merges) % 500 == 0:
                print(f"  {len(merges)}/{n_merges} merges")
        return cls(merges)

    # ---------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk):
        ids = self._cache.get(chunk)
        if ids is not None:
            return ids
        ids = list(chunk.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            best = None
            best_rank = None
            for p in zip(ids, ids[1:]):
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = p, r
            if best is None:
                break
            ids = _merge(ids, best, 256 + best_rank)
        if len(self._cache) < 1_000_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text):
        """Encode text, treating any special-token text as ordinary characters."""
        out = []
        for chunk in SPLIT.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text):
        """Encode text; the literal string <|endoftext|> becomes the EOT token."""
        out = []
        for i, part in enumerate(text.split(EOT)):
            if i:
                out.append(self.eot_id)
            out.extend(self.encode_ordinary(part))
        return out

    # ---------------------------------------------------------------- decoding
    def token_bytes(self, i):
        return EOT.encode("utf-8") if i == self.eot_id else self.vocab[i]

    def decode(self, ids):
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- storage
    def to_json(self):
        return json.dumps(
            {"format": FORMAT, "merges": [list(m) for m in self.merges], "special": {EOT: self.eot_id}},
            separators=(",", ":"),
        )

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} tokenizer file")
        return cls(data["merges"])

    def fingerprint(self):
        """Short hash that identifies this exact set of merges."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()[:16]
