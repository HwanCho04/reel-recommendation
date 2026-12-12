"""Content-based filtering with pretrained video embeddings."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def align_embeddings(catalog_ids: np.ndarray, emb_ids: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """Embedding matrix aligned to catalog order; NaN rows for videos without one."""
    order = np.argsort(emb_ids)
    sorted_ids = emb_ids[order]
    pos = np.searchsorted(sorted_ids, catalog_ids).clip(max=len(sorted_ids) - 1)
    found = sorted_ids[pos] == catalog_ids
    out = np.full((len(catalog_ids), emb.shape[1]), np.nan, dtype=np.float32)
    out[found] = emb[order[pos[found]]]
    return out


class ContentModel:
    """User profile = engagement-weighted mean of liked/watched video embeddings.

    Videos are scored by cosine similarity to the profile.
    """

    def __init__(self):
        self.item_unit = self.user_profiles = self.has_signal = None

    def fit(self, signal: sp.csr_matrix, item_emb: np.ndarray) -> "ContentModel":
        emb = np.nan_to_num(item_emb, nan=0.0)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self.item_unit = np.divide(emb, norms, out=np.zeros_like(emb), where=norms > 0)
        profiles = signal @ self.item_unit                  # weighted sum
        p_norm = np.linalg.norm(profiles, axis=1, keepdims=True)
        self.user_profiles = np.divide(profiles, p_norm, out=np.zeros_like(profiles),
                                       where=p_norm > 0).astype(np.float32)
        self.has_signal = p_norm.ravel() > 0
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_profiles[users] @ self.item_unit.T
