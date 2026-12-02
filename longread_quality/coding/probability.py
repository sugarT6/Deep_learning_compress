"""Canonical integer CDF for a 94-class quality prediction."""

import numpy as np

from longread_quality.data.fastq import Q_ALPHABET_SIZE
TOTAL = 65536


def logits_to_cdf(logits):
    """Give every Q positive frequency and retain the floor row total."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != Q_ALPHABET_SIZE:
        raise ValueError("quality predictions must have 94 classes")
    if not np.isfinite(values).all():
        raise ValueError("non-finite quality prediction")
    weights = np.exp(values - values.max(axis=1, keepdims=True))
    probabilities = weights / weights.sum(axis=1, keepdims=True)
    frequencies = np.floor(probabilities * (TOTAL - Q_ALPHABET_SIZE)).astype(np.int64)
    frequencies += 1
    cdf = np.empty((len(values), Q_ALPHABET_SIZE + 1), dtype=np.int64)
    cdf[:, 0] = 0
    np.cumsum(frequencies, axis=1, out=cdf[:, 1:])
    return cdf
