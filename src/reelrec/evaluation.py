"""Top-K ranking, ranking metrics, and paired bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config as C


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def recommend_topk(model, users: np.ndarray, seen: sp.csr_matrix, k: int = C.K,
                   fallback=None, batch_size: int = C.SCORE_BATCH_SIZE,
                   candidates: np.ndarray | None = None) -> np.ndarray:
    """Top-k video indices per user (rows aligned with `users`).

    Users for whom `model.has_signal` is False get the fallback model's ranking
    (popularity), so every model is scored on the same users. Videos outside the
    `candidates` mask (not in circulation) are never recommended.
    """
    users = np.asarray(users, dtype=np.int64)
    out = np.empty((len(users), k), dtype=np.int64)
    has_signal = getattr(model, "has_signal", None)
    for start in range(0, len(users), batch_size):
        u = users[start:start + batch_size]
        scores = np.asarray(model.score(u), dtype=np.float32).copy()
        if fallback is not None and has_signal is not None:
            cold = ~has_signal[u]
            if cold.any():
                scores[cold] = fallback.score(u[cold])
        if candidates is not None:
            scores[:, ~candidates] = -np.inf
        if C.EXCLUDE_SEEN:
            s = seen[u].tocoo()
            scores[s.row, s.col] = -np.inf
        top = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
        out[start:start + len(u)] = np.take_along_axis(top, order, axis=1)
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def per_user_metrics(topk: np.ndarray, users: np.ndarray, truth: dict, k: int = C.K) -> pd.DataFrame:
    """NDCG@k, Recall@k, Precision@k and HitRate@k for each user."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    rows = []
    for u, recs in zip(users, topk):
        rel = truth[int(u)]
        hits = np.isin(recs[:k], rel)
        n_hits = hits.sum()
        idcg = discounts[: min(len(rel), k)].sum()
        rows.append((u, (hits * discounts).sum() / idcg, n_hits / len(rel),
                     n_hits / k, float(n_hits > 0), len(rel)))
    return pd.DataFrame(rows, columns=["uidx", "ndcg", "recall", "precision", "hit", "n_relevant"])


def intra_list_diversity(topk: np.ndarray, item_emb: np.ndarray) -> float:
    """Mean (1 - cosine similarity) between pairs of videos in each top-k list."""
    norm = item_emb / np.linalg.norm(item_emb, axis=1, keepdims=True)
    E = norm[topk]                                       # (n, k, d), NaN rows if no embedding
    sims = np.einsum("nkd,njd->nkj", E, E)
    k = topk.shape[1]
    off = ~np.eye(k, dtype=bool)
    return float(np.nanmean(1.0 - sims[:, off]))


def evaluate(name: str, model, split, truth: dict, seen: sp.csr_matrix,
             fallback=None, item_emb: np.ndarray | None = None, k: int = C.K):
    """Score one model. Returns (summary dict, per-user metrics DataFrame)."""
    users = np.array(sorted(truth), dtype=np.int64)
    topk = recommend_topk(model, users, seen, k=k, fallback=fallback,
                          candidates=split.candidates)
    per_user = per_user_metrics(topk, users, truth, k)
    has_signal = getattr(model, "has_signal", None)
    summary = {
        "model": name,
        "users": len(users),
        f"ndcg@{k}": per_user["ndcg"].mean(),
        f"recall@{k}": per_user["recall"].mean(),
        f"precision@{k}": per_user["precision"].mean(),
        f"hit@{k}": per_user["hit"].mean(),
        "coverage": len(np.unique(topk)) / split.n_candidates,
        "personalized_share": float(has_signal[users].mean()) if has_signal is not None else 0.0,
    }
    if item_emb is not None:
        summary["diversity"] = intra_list_diversity(topk, item_emb)
    per_user.insert(0, "model", name)
    return summary, per_user


# --------------------------------------------------------------------------
# Uncertainty
# --------------------------------------------------------------------------
def bootstrap_ci(values: np.ndarray, n_boot: int = C.N_BOOTSTRAP, seed: int = C.SEED,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of per-user values."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = values[rng.integers(0, len(values), len(values))].mean()
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def paired_difference(per_user: pd.DataFrame, model: str, reference: str,
                      metric: str = "ndcg") -> dict:
    """Mean per-user difference (model - reference) with a paired bootstrap CI."""
    wide = per_user.pivot(index="uidx", columns="model", values=metric)
    diff = (wide[model] - wide[reference]).to_numpy()
    lo, hi = bootstrap_ci(diff)
    return {"model": model, "reference": reference, "metric": metric,
            "mean_diff": float(diff.mean()), "ci_low": lo, "ci_high": hi,
            "significant": bool(lo > 0 or hi < 0)}


def summary_with_ci(summaries: list[dict], per_user: pd.DataFrame, k: int = C.K) -> pd.DataFrame:
    """Add a 95% bootstrap CI for NDCG@k to each model summary row."""
    table = pd.DataFrame(summaries)
    lows, highs = [], []
    for name in table["model"]:
        lo, hi = bootstrap_ci(per_user.loc[per_user["model"] == name, "ndcg"].to_numpy())
        lows.append(lo)
        highs.append(hi)
    pos = table.columns.get_loc(f"ndcg@{k}") + 1
    table.insert(pos, "ndcg_ci_low", lows)
    table.insert(pos + 1, "ndcg_ci_high", highs)
    return table
