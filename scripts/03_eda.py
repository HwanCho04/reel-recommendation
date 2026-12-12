"""Exploratory analysis of the processed interactions.

Figures (results/figures/):
    eda_long_tail.png         user activity and video popularity (log-log)
    eda_watch_ratio.png       distribution of watch ratio
    eda_like_by_watch.png     like rate by watch-ratio bucket (how watch time relates to likes)
Tables (results/tables/):
    eda_signal_rates.csv, eda_like_by_watch.csv

Usage:
    python scripts/03_eda.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec import config as C  # noqa: E402
from reelrec.data import load_interactions  # noqa: E402
from reelrec.io_utils import log  # noqa: E402
from reelrec.plotting import BLUE, GRID, TEXT, TEXT_2, _save, plt  # noqa: E402


def main():
    C.ensure_dirs()
    df = load_interactions()
    train = df[df["split"] == "train"]

    # Signal rates
    rates = pd.DataFrame({
        "signal": C.FLAG_COLS,
        "rate_pct": [100 * train[c].mean() for c in C.FLAG_COLS],
    })
    rates.to_csv(C.TABLES_DIR / "eda_signal_rates.csv", index=False)
    log.info("\n" + rates.to_string(index=False))

    # Long tail: interactions per user / per video, sorted by rank
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7), sharey=True)
    for ax, col, label in zip(axes, ["user_id", "item_id"], ["Users", "Videos"]):
        counts = np.sort(train.groupby(col).size().to_numpy())[::-1]
        ax.loglog(np.arange(1, len(counts) + 1), counts, color=BLUE, linewidth=2)
        ax.set_xlabel(f"{label} (rank)")
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.text(0.95, 0.92, f"median = {int(np.median(counts))}", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color=TEXT)
    axes[0].set_ylabel("Interactions")
    _save(fig, C.FIGURES_DIR / "eda_long_tail.png")

    # Watch-ratio distribution
    wr = train["watch_ratio"].dropna().clip(upper=3)
    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    ax.hist(wr, bins=60, color=BLUE, edgecolor="white", linewidth=0.3)
    ax.axvline(C.WATCH_MIN_RATIO, color=TEXT_2, linestyle="--", linewidth=0.8)
    ax.text(C.WATCH_MIN_RATIO, ax.get_ylim()[1] * 0.95, f" watch threshold {C.WATCH_MIN_RATIO}",
            fontsize=6.5, color=TEXT, va="top")
    ax.set_xlabel("Watch ratio (timespent / duration, capped at 3)")
    ax.set_ylabel("Views")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _save(fig, C.FIGURES_DIR / "eda_watch_ratio.png")

    # Like rate by watch-ratio bucket
    bins = [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, np.inf]
    labels = ["<0.1", "0.1-0.25", "0.25-0.5", "0.5-0.75", "0.75-1", "1-1.5", "1.5-2", ">2"]
    b = pd.cut(train["watch_ratio"], bins=bins, labels=labels, right=False)
    lw = train.groupby(b, observed=False).agg(views=("like", "size"), like_rate=("like", "mean"))
    lw["like_rate_pct"] = 100 * lw["like_rate"]
    lw.drop(columns="like_rate").to_csv(C.TABLES_DIR / "eda_like_by_watch.csv")
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ax.bar(labels, lw["like_rate_pct"], color=BLUE, width=0.7)
    ax.set_xlabel("Watch ratio")
    ax.set_ylabel("Like rate (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _save(fig, C.FIGURES_DIR / "eda_like_by_watch.png")
    log.info("\n" + lw.to_string())
    log.info(f"Figures saved to {C.FIGURES_DIR}")


if __name__ == "__main__":
    main()
