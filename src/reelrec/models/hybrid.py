"""Weighted hybrid of collaborative and content scores.

    hybrid = alpha * norm(CF score) + (1 - alpha) * norm(content score)

Scores are min-max normalized per user over the candidate catalog so the two
models are on the same 0-1 scale. alpha = 1 is pure CF, alpha = 0 pure content.
"""
from __future__ import annotations

import numpy as np


def _minmax_rows(s: np.ndarray) -> np.ndarray:
    lo = s.min(axis=1, keepdims=True)
    rng = s.max(axis=1, keepdims=True) - lo
    return np.divide(s - lo, rng, out=np.zeros_like(s), where=rng > 0)


class HybridModel:
    def __init__(self, cf_model, content_model, alpha: float = 0.5):
        self.cf, self.content, self.alpha = cf_model, content_model, alpha
        self.has_signal = cf_model.has_signal | content_model.has_signal

    def score(self, users: np.ndarray) -> np.ndarray:
        cf = _minmax_rows(np.asarray(self.cf.score(users), dtype=np.float32))
        ct = _minmax_rows(np.asarray(self.content.score(users), dtype=np.float32))
        # If only one component has signal for a user, use that one alone.
        a = np.full((len(users), 1), self.alpha, dtype=np.float32)
        a[~self.cf.has_signal[users]] = 0.0
        a[~self.content.has_signal[users]] = 1.0
        return a * cf + (1.0 - a) * ct
