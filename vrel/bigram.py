"""Bigram baseline: predicts each token only from the one before it, by counting.

This is the simplest possible language model. Vrel has to beat it by a wide
margin for its attention layers to be worth anything.
"""

import numpy as np


def bigram_loss(train, val, vocab_size, k=0.1):
    """Mean negative log-probability on `val`, using add-k smoothed bigram counts from `train`."""
    train = np.asarray(train, dtype=np.int64)
    val = np.asarray(val, dtype=np.int64)
    V = vocab_size
    counts = np.bincount(train[:-1] * V + train[1:], minlength=V * V).astype(np.float32).reshape(V, V)
    counts += k
    row_sums = counts.sum(axis=1)
    a, b = val[:-1], val[1:]
    logp = np.log(counts[a, b]) - np.log(row_sums[a])
    return float(-logp.mean())
