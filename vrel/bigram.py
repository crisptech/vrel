"""Bigram baseline: predicts each token only from the one before it, by counting.

This is the simplest possible language model. Vrel has to beat it by a wide
margin for its attention layers to be worth anything.
"""

import numpy as np


def bigram_loss(train, val, vocab_size, k=0.1, chunk=50_000_000):
    """Mean negative log-probability on `val`, using add-k smoothed bigram counts from `train`."""
    V = vocab_size
    counts = np.zeros(V * V, dtype=np.int64)
    # Count in slices so even hundreds of millions of tokens fit in memory. Each slice
    # overlaps the next by one token so the pair across the boundary is counted once.
    for start in range(0, max(1, len(train) - 1), chunk):
        a = np.asarray(train[start:start + chunk + 1], dtype=np.int64)
        counts += np.bincount(a[:-1] * V + a[1:], minlength=V * V)
    counts = counts.astype(np.float32).reshape(V, V)
    val = np.asarray(val, dtype=np.int64)
    counts += k
    row_sums = counts.sum(axis=1)
    a, b = val[:-1], val[1:]
    logp = np.log(counts[a, b]) - np.log(row_sums[a])
    return float(-logp.mean())
