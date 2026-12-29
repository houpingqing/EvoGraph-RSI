"""Deterministic synthetic probabilities for a smoke test. Never benchmark data."""

import numpy as np
from evograph.reader.views import EVO_FLAGS


def sample():
    rng = np.random.default_rng(42)
    n = 360
    logits = rng.normal(size=(n, 23, 4))
    logits[:, :, 0] += 0.4
    logits[:, 11, 0] += 1.25
    probs = np.exp(logits)
    return dict(
        p=probs / probs.sum(2, keepdims=True),
        tokens=np.full((n, 23), 2086),
        fold=np.arange(n) // 120,
        flags=rng.random((n, len(EVO_FLAGS))) < 0.35,
        windows=rng.integers(10, 250, n),
        latency_ms=np.ones((n, 23)),
    )
