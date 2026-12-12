"""Clean the raw interactions, add features, run data-quality checks, and save.

Steps
  1. Load train / validation / test weeks of the subset.
  2. Join video duration from items metadata; compute watch_ratio.
  3. Optional: keep a random sample of users (config.N_USERS / --n-users).
  4. Data-quality report -> results/tables/data_quality.csv
  5. Save data/processed/interactions.parquet and items.parquet.
  6. Keep only the embeddings of videos in the subset -> data/processed/item_embeddings.npz

Usage:
    python scripts/02_prepare_data.py [--n-users 10000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec import config as C  # noqa: E402
from reelrec.data import (PROCESSED_EMB, PROCESSED_INTERACTIONS, PROCESSED_ITEMS,  # noqa: E402
                          filter_embeddings, load_raw_interactions)
from reelrec.features import add_watch_ratio  # noqa: E402
from reelrec.io_utils import log, read_table, timer, write_table  # noqa: E402


def quality_report(raw: pd.DataFrame, df: pd.DataFrame, n_emb: int | None) -> pd.DataFrame:
    n_users, n_items = df["user_id"].nunique(), df["item_id"].nunique()
    rows = [
        ("Interactions (raw rows)", len(raw)),
        ("Interactions (after cleaning)", len(df)),
        ("Users", n_users),
        ("Videos", n_items),
        ("Weeks", df["week"].nunique()),
        ("Train / val / test rows", " / ".join(str((df["split"] == s).sum())
                                              for s in ("train", "val", "test"))),
        ("Interaction density (%)", round(100 * len(df) / (n_users * n_items), 4)),
        ("Mean interactions per user", round(len(df) / n_users, 1)),
        ("Median interactions per user", int(df.groupby("user_id").size().median())),
        ("Mean interactions per video", round(len(df) / n_items, 1)),
        ("Median interactions per video", int(df.groupby("item_id").size().median())),
        ("Missing values (any column)", int(raw.isna().sum().sum())),
        ("Exact duplicate rows", int(raw.duplicated().sum())),
        ("Repeat views (same user-video)", int(len(df) - len(df.drop_duplicates(["user_id", "item_id"])))),
        ("Rows with missing duration", int(df["duration"].isna().sum())),
        ("Rows with zero duration", int((df["duration"] == 0).sum())),
        ("Rows at timespent cap (255 s)", int((df["timespent"] == 255).sum())),
    ]
    for c in C.FLAG_COLS:
        rows.append((f"{c} rate (%)", round(100 * df[c].mean(), 3)))
    wr = df["watch_ratio"]
    rows += [
        ("Median watch ratio", round(float(wr.median()), 3)),
        (f"Views with watch ratio >= {C.WATCH_MIN_RATIO} (%)", round(100 * (wr >= C.WATCH_MIN_RATIO).mean(), 2)),
        ("Views watched to the end (%)", round(100 * (wr >= 1.0).mean(), 2)),
    ]
    if n_emb is not None:
        rows.append(("Videos with an embedding (%)", round(100 * n_emb / n_items, 2)))
    return pd.DataFrame(rows, columns=["check", "value"])


def main(n_users: int | None):
    C.ensure_dirs()
    timings = {}
    with timer("load raw interactions", timings):
        raw = load_raw_interactions()
    log.info(f"Loaded {len(raw):,} rows: {raw['split'].value_counts().to_dict()}")

    items = read_table(C.ITEMS_METADATA_PATH)
    items = items[items["item_id"].isin(raw["item_id"].unique())].reset_index(drop=True)
    df = raw.merge(items[["item_id", "author_id", "duration"]], on="item_id", how="left")
    df = add_watch_ratio(df)
    for c in C.FLAG_COLS:
        df[c] = df[c].fillna(False).astype(bool)

    if n_users:
        rng = np.random.default_rng(C.SEED)
        all_users = df["user_id"].unique()
        keep = rng.choice(all_users, size=min(n_users, len(all_users)), replace=False)
        df = df[df["user_id"].isin(keep)].reset_index(drop=True)
        log.info(f"Sampled {len(keep):,} users -> {len(df):,} rows")

    # Embeddings for videos that remain
    n_emb = None
    if C.EMBEDDINGS_NPZ_PATH.exists():
        with timer("filter embeddings", timings):
            ids, emb = filter_embeddings(C.EMBEDDINGS_NPZ_PATH, df["item_id"].unique())
        np.savez(PROCESSED_EMB, item_id=ids, embedding=emb.astype(np.float16))
        n_emb = len(ids)
    else:
        log.warning("Embeddings not downloaded; content/hybrid models will be unavailable.")

    report = quality_report(raw, df, n_emb)
    report.to_csv(C.TABLES_DIR / "data_quality.csv", index=False)
    print(report.to_string(index=False))

    keep_cols = ["user_id", "item_id", "author_id", "week", "split", "place", "platform",
                 "timespent", "duration", "watch_ratio", *C.FLAG_COLS]
    write_table(df[[c for c in keep_cols if c in df.columns]], PROCESSED_INTERACTIONS)
    write_table(items, PROCESSED_ITEMS)
    log.info(f"Saved processed data to {C.PROCESSED_DIR}  timings={timings}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-users", type=int, default=C.N_USERS,
                   help="random sample of users (default: all users)")
    main(p.parse_args().n_users)
