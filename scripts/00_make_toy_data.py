"""Generate a small synthetic dataset with the same layout and columns as VK-LSVD.

Useful for checking the whole pipeline end to end in a minute without
downloading anything. Users have hidden tastes over video topics, and
watch time, likes, shares and bookmarks are more likely when topics match, so
personalized models should beat popularity on this data.

Usage:
    python scripts/00_make_toy_data.py
    # then run every other script with the data dir redirected, e.g. (bash)
    REELREC_DATA_DIR=data/toy REELREC_RESULTS_DIR=results/toy python scripts/02_prepare_data.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec.io_utils import log, write_table  # noqa: E402


def main(out_dir: Path, n_users: int, n_items: int, n_topics: int, seed: int):
    rng = np.random.default_rng(seed)
    raw = out_dir / "raw"
    sub = raw / "subsamples" / "ur0.01_ir0.01"

    # Hidden structure: topic per video, topic preferences per user.
    item_topic = rng.integers(0, n_topics, n_items)
    centers = rng.standard_normal((n_topics, 64))
    emb = centers[item_topic] + 0.8 * rng.standard_normal((n_items, 64))
    item_pop = rng.pareto(1.5, n_items) + 1
    duration = rng.integers(5, 120, n_items).astype(np.uint8)
    duration[rng.random(n_items) < 0.002] = 0          # a few invalid durations
    user_pref = rng.dirichlet(np.full(n_topics, 0.3), n_users)
    activity = (rng.pareto(1.2, n_users) + 1) * 1.5

    item_ids = rng.choice(np.arange(1, 10 * n_items), n_items, replace=False).astype(np.uint32)
    user_ids = rng.choice(np.arange(1, 10 * n_users), n_users, replace=False).astype(np.uint32)

    def week_rows(week: int) -> pd.DataFrame:
        n_per_user = rng.poisson(np.minimum(activity, 40))
        users = np.repeat(np.arange(n_users), n_per_user)
        # exposure: mix of popular videos and taste-matching videos
        topic = np.array([rng.choice(n_topics, p=user_pref[u]) for u in users])
        pop_p = item_pop / item_pop.sum()
        items = rng.choice(n_items, len(users), p=pop_p)
        by_topic = {t: np.flatnonzero(item_topic == t) for t in range(n_topics)}
        tailored = rng.random(len(users)) < 0.6
        items[tailored] = [rng.choice(by_topic[t]) for t in topic[tailored]]
        match = user_pref[users, item_topic[items]]
        ratio = np.clip(rng.gamma(1 + 6 * match, 0.15), 0, 3)
        timespent = np.clip(ratio * duration[items], 0, 255).astype(np.uint8)
        like = rng.random(len(users)) < 0.01 + 0.25 * match
        return pd.DataFrame({
            "user_id": user_ids[users], "item_id": item_ids[items],
            "place": rng.integers(0, 3, len(users)).astype(np.uint8),
            "platform": rng.integers(0, 4, len(users)).astype(np.uint8),
            "agent": rng.integers(0, 5, len(users)).astype(np.uint8),
            "timespent": timespent, "like": like,
            "dislike": rng.random(len(users)) < 0.01 * (1 - match),
            "share": rng.random(len(users)) < 0.04 * match,
            "bookmark": rng.random(len(users)) < 0.05 * match,
            "click_on_author": rng.random(len(users)) < 0.02,
            "open_comments": rng.random(len(users)) < 0.03,
        })

    for week in range(27):
        folder = "train" if week <= 24 else ("validation" if week == 25 else "test")
        write_table(week_rows(week), sub / folder / f"week_{week:02d}.parquet")

    write_table(pd.DataFrame({
        "item_id": item_ids, "author_id": rng.integers(0, n_items // 10, n_items).astype(np.uint32),
        "duration": duration, "train_interactions_rank": np.argsort(-item_pop).astype(np.uint32),
    }), raw / "metadata" / "items_metadata.parquet")
    # Embeddings for every video plus some extra ids (like the full archive).
    extra = np.arange(10 * n_items, 10 * n_items + 500, dtype=np.uint32)
    np.savez(raw / "metadata" / "item_embeddings.npz",
             item_id=np.concatenate([item_ids, extra]),
             embedding=np.vstack([emb, rng.standard_normal((500, 64))]).astype(np.float16))
    log.info(f"Toy dataset written to {raw}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/toy"))
    p.add_argument("--users", type=int, default=3000)
    p.add_argument("--items", type=int, default=4000)
    p.add_argument("--topics", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    main(a.out, a.users, a.items, a.topics, a.seed)
