"""Non-personalized popularity baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import aggregate_pairs, pair_signal


class PopularityModel:
    """Ranks every video by how many users engaged with it in history.

    score_by='positive' counts users with a positive engagement signal (any
    signal in the chosen variant); score_by='views' counts all viewers.
    recent_weeks restricts the count to the last N weeks of history.
    """

    has_signal = None  # not personalized: same ranking for every user

    def __init__(self, score_by: str = "positive", variant: str = "all_signals",
                 recent_weeks: int | None = None):
        self.score_by = score_by
        self.variant = variant
        self.recent_weeks = recent_weeks
        self.item_scores: np.ndarray | None = None

    def fit(self, history: pd.DataFrame, pairs: pd.DataFrame, n_items: int) -> "PopularityModel":
        if self.recent_weeks:
            last = history["week"].max()
            recent = history[history["week"] > last - self.recent_weeks]
            pairs = aggregate_pairs(recent)
        if self.score_by == "views":
            counts = np.bincount(pairs["iidx"], minlength=n_items)
        else:
            positive = pair_signal(pairs, self.variant) > 0
            counts = np.bincount(pairs["iidx"][positive], minlength=n_items)
        # Tiny tie-breaker on total views so videos with equal counts are ordered.
        views = np.bincount(pairs["iidx"], minlength=n_items)
        self.item_scores = (counts + views / (views.max() + 1.0)).astype(np.float32)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.item_scores, (len(users), len(self.item_scores)))
