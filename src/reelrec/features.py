"""Engagement features: watch ratio, training signals, and held-out relevance labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config as C
from .data import SplitData


def add_watch_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """watch_ratio = timespent / duration; NaN where duration is missing or zero."""
    dur = df["duration"].astype("float32")
    ratio = df["timespent"].astype("float32") / dur.where(dur > 0)
    return df.assign(watch_ratio=ratio.astype("float32"))


def watch_component(ratio: pd.Series | np.ndarray) -> np.ndarray:
    """Graded watch signal in [WATCH_MIN_RATIO, WATCH_RATIO_CAP]; 0 for skips/unknown."""
    r = np.nan_to_num(np.asarray(ratio, dtype=np.float32), nan=0.0)
    return np.where(r >= C.WATCH_MIN_RATIO, np.minimum(r, C.WATCH_RATIO_CAP), 0.0).astype(np.float32)


def aggregate_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse repeated views into one row per (user, video).

    Flags use 'any' (max); watch ratio uses the best view (max).
    Expects uidx/iidx columns (from build_split).
    """
    agg = {c: "max" for c in ["like", "dislike", "share", "bookmark"]}
    agg["watch_ratio"] = "max"
    out = df.groupby(["uidx", "iidx"], sort=False).agg(agg).reset_index()
    out["n_views"] = df.groupby(["uidx", "iidx"], sort=False).size().to_numpy()
    return out


def pair_signal(pairs: pd.DataFrame, variant: str) -> np.ndarray:
    """Weighted engagement signal per (user, video) for one SIGNAL_VARIANTS entry."""
    weights = C.SIGNAL_VARIANTS[variant]
    s = np.zeros(len(pairs), dtype=np.float32)
    for name, w in weights.items():
        if name == "watch":
            s += w * watch_component(pairs["watch_ratio"])
        else:
            s += w * pairs[name].to_numpy(dtype=np.float32)
    s[pairs["dislike"].to_numpy(dtype=bool)] = 0.0   # a dislike overrides everything
    return s


def signal_matrix(pairs: pd.DataFrame, split: SplitData, variant: str) -> sp.csr_matrix:
    """Users x videos sparse matrix of positive training signal (zeros dropped)."""
    s = pair_signal(pairs, variant)
    keep = s > 0
    m = sp.csr_matrix(
        (s[keep], (pairs["uidx"].to_numpy()[keep], pairs["iidx"].to_numpy()[keep])),
        shape=(split.n_users, split.n_items), dtype=np.float32,
    )
    m.sum_duplicates()
    return m


def seen_matrix(pairs: pd.DataFrame, split: SplitData) -> sp.csr_matrix:
    """Binary users x videos matrix of everything a user viewed in history."""
    ones = np.ones(len(pairs), dtype=np.float32)
    return sp.csr_matrix((ones, (pairs["uidx"], pairs["iidx"])),
                         shape=(split.n_users, split.n_items))


def relevance_mask(df: pd.DataFrame, definition: str) -> np.ndarray:
    """Boolean mask of held-out rows that count as relevant under a definition."""
    explicit = (df["like"] | df["share"] | df["bookmark"]).to_numpy(dtype=bool)
    no_dislike = ~df["dislike"].to_numpy(dtype=bool)
    if definition == "explicit":
        rel = explicit
    elif definition == "engaged":
        full = np.nan_to_num(df["watch_ratio"].to_numpy(dtype=np.float32)) >= C.ENGAGED_MIN_RATIO
        rel = explicit | full
    else:
        raise ValueError(f"Unknown relevance definition: {definition}")
    return rel & no_dislike


def build_ground_truth(split: SplitData, seen: sp.csr_matrix, definition: str):
    """Relevant held-out videos per evaluable user.

    Returns (truth, stats) where truth maps user index -> array of video indices.
    A user is evaluable if they have history and >= 1 relevant, in-catalog,
    not-previously-seen video in the held-out week.
    """
    ev = split.eval
    rel = ev[relevance_mask(ev, definition)]
    stats = {
        "relevance": definition,
        "relevant_rows": int(len(rel)),
        "relevant_rows_new_user": int((rel["uidx"] < 0).sum()),
        "relevant_rows_cold_item": int(((rel["uidx"] >= 0) & (rel["iidx"] < 0)).sum()),
    }
    rel = rel[(rel["uidx"] >= 0) & (rel["iidx"] >= 0)][["uidx", "iidx"]].drop_duplicates()
    if C.EXCLUDE_SEEN and len(rel):
        was_seen = np.asarray(seen[rel["uidx"].to_numpy(), rel["iidx"].to_numpy()]).ravel() > 0
        stats["relevant_rows_seen_before"] = int(was_seen.sum())
        rel = rel[~was_seen]
    truth = {int(u): g.to_numpy() for u, g in rel.groupby("uidx")["iidx"]}
    stats["eval_users"] = len(truth)
    stats["eval_pairs"] = int(len(rel))
    return truth, stats
