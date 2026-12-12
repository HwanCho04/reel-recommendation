"""Experiment 3 (RQ3): how does performance vary with the amount of history?

Refits the test-week models from 06_hybrid_comparison.py (same seed, same tuned
parameters and hybrid alpha, so the results match script 06) and breaks
performance down two ways:

    Users  : NDCG@10 per user, grouped by the user's number of past interactions.
    Videos : hit rate per relevant (user, video) pair -- was the video in that
             user's top 10? -- grouped by the video's number of past interactions.
             Relevant videos with no history at all cannot be ranked by any
             model; their count is reported separately.

Outputs
    results/tables/history_users.csv, history_users_paired.csv
    results/tables/history_videos.csv
    results/figures/history_users_<relevance>.png
    results/figures/history_videos_<relevance>.png
    report/figures/fig_history.pdf        (two-panel figure for the paper, primary relevance)

Usage:
    python scripts/08_history_analysis.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec import config as C  # noqa: E402
from reelrec.data import load_embeddings, load_interactions  # noqa: E402
from reelrec.evaluation import bootstrap_ci, per_user_metrics, recommend_topk  # noqa: E402
from reelrec.io_utils import load_json, log, timer  # noqa: E402
from reelrec.models.hybrid import HybridModel  # noqa: E402
from reelrec.pipeline import fit_components, load_stage, paired_table  # noqa: E402
from reelrec.plotting import GRID, SERIES, _save, plt  # noqa: E402

USER_BINS = [0, 5, 20, 50, 100, np.inf]
USER_LABELS = ["1-5", "6-20", "21-50", "51-100", "100+"]
VIDEO_BINS = [0, 5, 20, 100, 500, np.inf]
VIDEO_LABELS = ["1-5", "6-20", "21-100", "101-500", "500+"]
MODELS = ["pop_recent", "als", "content", "hybrid"]
LABELS = {"pop_recent": "Popularity (last week)", "als": "Collaborative (ALS)",
          "content": "Content-based", "hybrid": "Hybrid"}


def ci_rows(df, keys, value):
    rows = []
    for k, g in df.groupby(keys, observed=True):
        lo, hi = bootstrap_ci(g[value].to_numpy())
        rows.append({**dict(zip(keys, k)), "n": len(g), value: g[value].mean(),
                     "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def line_panel(ax, table, value, labels_order, xlabel, ylabel):
    present = set(table["bin"].astype(str))
    labels_order = [b for b in labels_order if b in present]   # skip empty bins
    x = np.arange(len(labels_order))
    for j, m in enumerate(MODELS):
        t = table[table["model"] == m].assign(bin=lambda d: d["bin"].astype(str))
        t = t.set_index("bin").reindex(labels_order)
        off = (j - 1.5) * 0.06
        ax.errorbar(x + off, t[value], yerr=[t[value] - t["ci_low"], t["ci_high"] - t[value]],
                    color=SERIES[j], marker="o", markersize=4, linewidth=2, capsize=2,
                    elinewidth=0.8, label=LABELS[m])
    n = table.groupby(table["bin"].astype(str))["n"].max().reindex(labels_order)
    ax.set_xticks(x, [f"{b}\n(n={int(c):,})" for b, c in zip(labels_order, n)])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    C.ensure_dirs()
    hp = load_json(C.RESULTS_DIR / "hybrid_params.json")
    signal, alpha = hp["signal"], hp["alpha"]
    df = load_interactions()
    emb_ids, emb = load_embeddings()

    st = load_stage("test", df)
    with timer("fit test-week models"):
        pop, als, content, _ = fit_components(st, signal, emb_ids, emb)
    models = {"pop_recent": pop, "als": als, "content": content,
              "hybrid": HybridModel(als, content, alpha)}

    user_hist = np.bincount(st.split.train["uidx"], minlength=st.split.n_users)
    video_hist = np.bincount(st.split.train["iidx"], minlength=st.split.n_items)

    user_rows, pair_rows, per_user_all = [], [], []
    for rel in C.RELEVANCE_DEFS:
        truth = st.truth[rel]
        users = np.array(sorted(truth), dtype=np.int64)
        for name, model in models.items():
            topk = recommend_topk(model, users, st.seen, fallback=pop,
                                  candidates=st.split.candidates)
            pu = per_user_metrics(topk, users, truth)
            pu["model"], pu["relevance"] = name, rel
            per_user_all.append(pu)
            # one row per relevant (user, video) pair: hit or miss
            for u, recs in zip(users, topk):
                items = truth[int(u)]
                pair_rows.append(pd.DataFrame({
                    "relevance": rel, "model": name, "uidx": u, "iidx": items,
                    "hit": np.isin(items, recs).astype(float)}))
        log.info(f"[{rel}] scored {len(users):,} users")

    pu = pd.concat(per_user_all, ignore_index=True)
    pu["history"] = user_hist[pu["uidx"].to_numpy()]
    pu["bin"] = pd.cut(pu["history"], USER_BINS, labels=USER_LABELS)
    users_tbl = ci_rows(pu, ["relevance", "bin", "model"], "ndcg")
    users_tbl.to_csv(C.TABLES_DIR / "history_users.csv", index=False)

    pu_paired = pu.assign(stage="test")
    paired = paired_table(pu_paired, [("hybrid", "als"), ("als", "pop_recent"),
                                      ("content", "pop_recent"), ("hybrid", "pop_recent")],
                          by=("relevance", "bin"))
    paired.to_csv(C.TABLES_DIR / "history_users_paired.csv", index=False)

    pairs = pd.concat(pair_rows, ignore_index=True)
    pairs["history"] = video_hist[pairs["iidx"].to_numpy()]
    pairs["bin"] = pd.cut(pairs["history"], VIDEO_BINS, labels=VIDEO_LABELS)
    videos_tbl = ci_rows(pairs, ["relevance", "bin", "model"], "hit")
    cold = pd.DataFrame([{"relevance": r, "bin": "0 (new video)",
                          "n": st.truth_stats[r]["relevant_rows_cold_item"]}
                         for r in C.RELEVANCE_DEFS])
    pd.concat([videos_tbl, cold], ignore_index=True).to_csv(
        C.TABLES_DIR / "history_videos.csv", index=False)

    # figures: one per relevance for results/, plus the paper figure
    for rel in C.RELEVANCE_DEFS:
        u = users_tbl[users_tbl["relevance"] == rel]
        v = videos_tbl[videos_tbl["relevance"] == rel]
        for tbl, value, order, xl, yl, name in [
            (u, "ndcg", USER_LABELS, "User history (past interactions)", "NDCG@10", "users"),
            (v, "hit", VIDEO_LABELS, "Video history (past interactions)", "Hit rate @10", "videos"),
        ]:
            fig, ax = plt.subplots(figsize=(3.5, 2.2))
            line_panel(ax, tbl, value, order, xl, yl)
            ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower center",
                      bbox_to_anchor=(0.5, 1.0))
            _save(fig, C.FIGURES_DIR / f"history_{name}_{rel}.png")

    rel = C.PRIMARY_RELEVANCE
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.4))
    line_panel(axes[0], users_tbl[users_tbl["relevance"] == rel], "ndcg", USER_LABELS,
               "(a) User history (past interactions)", "NDCG@10")
    line_panel(axes[1], videos_tbl[videos_tbl["relevance"] == rel], "hit", VIDEO_LABELS,
               "(b) Video history (past interactions)", "Hit rate @10")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=6.5, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(h_pad=1.2)
    out = C.PROJECT_ROOT / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    _save(fig, out / "fig_history.pdf")

    print(users_tbl[users_tbl["relevance"] == rel].pivot(index="bin", columns="model", values="ndcg")
          .reindex(USER_LABELS)[MODELS].to_string(float_format="%.4f"))
    print(videos_tbl[videos_tbl["relevance"] == rel].pivot(index="bin", columns="model", values="hit")
          .reindex(VIDEO_LABELS)[MODELS].to_string(float_format="%.4f"))
    print("\nPaired NDCG@10 differences by user-history bin:")
    print(paired[paired["relevance"] == rel].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
