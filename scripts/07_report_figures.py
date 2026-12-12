"""Build the figures used in the IEEE report from the saved result tables.

Reads results/tables/*.csv (no model re-training) and writes vector PDFs to
report/figures/:
    fig_signal_by_group.pdf   test NDCG@10 by user group (explicit relevance)
    fig_alpha_sweep.pdf       validation NDCG@10 across hybrid weights

Usage:
    python scripts/07_report_figures.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec import config as C  # noqa: E402
from reelrec.plotting import alpha_sweep, group_bars  # noqa: E402

OUT = C.PROJECT_ROOT / "report" / "figures"
LABELS = {"pop_recent": "Popularity (last week)", "als_likes": "ALS: likes",
          "als_likes_watch": "ALS: likes + watch time"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    g = pd.read_csv(C.TABLES_DIR / "signal_comparison_by_group.csv")
    order = ["pop_recent", "als_likes", "als_likes_watch"]
    g = g[(g["stage"] == "test") & (g["relevance"] == C.PRIMARY_RELEVANCE) & g["model"].isin(order)]
    g = g.set_index("group").loc[["liked_before", "never_liked"]].reset_index()
    group_bars(g, OUT / "fig_signal_by_group.pdf", labels=LABELS, order=order)

    sweep = pd.read_csv(C.TABLES_DIR / "hybrid_alpha_sweep.csv")
    best = float(sweep.loc[sweep["ndcg@10"].idxmax(), "alpha"])
    alpha_sweep(sweep, OUT / "fig_alpha_sweep.pdf", best)
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
