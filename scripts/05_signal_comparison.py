"""Experiment 1: what does watch time add? Same ALS model, different training signals.

Every variant uses the identical model, users, candidate videos and relevance
labels; only the training signal changes:
    als_likes        likes only
    als_watch        watch ratio only (views with watch ratio >= WATCH_MIN_RATIO)
    als_likes_watch  likes + watch ratio
    als_all_signals  likes + watch ratio + shares + bookmarks
Users with no training signal under a variant fall back to recent popularity
(pop_recent, also the reference baseline). "personalized_share" reports the
share of users each variant actually personalizes.

To separate "watch time adds information" from "watch time adds reach", the
paired tests are also run within two user groups:
    liked_before   users with >= 1 like in history (likes-only ALS can personalize them)
    never_liked    users with no likes in history (likes-only ALS falls back to popularity)

With --tune, the ALS confidence weight alpha is picked per variant on the
validation week and saved to results/als_params.json (reused by script 06).

Outputs (suffix _all_candidates with --all-candidates)
    results/tables/signal_comparison.csv            metrics with 95% CIs
    results/tables/signal_comparison_paired.csv     paired NDCG differences
    results/tables/signal_comparison_by_group.csv   NDCG per user group
    results/tables/signal_comparison_by_group_paired.csv
    results/figures/signal_comparison_<relevance>.png
    results/figures/signal_by_group_<relevance>.png

Usage:
    python scripts/05_signal_comparison.py [--tune] [--all-candidates]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec import config as C  # noqa: E402
from reelrec.data import load_interactions  # noqa: E402
from reelrec.evaluation import bootstrap_ci, evaluate  # noqa: E402
from reelrec.io_utils import load_json, log, save_json, timer  # noqa: E402
from reelrec.models.als import ALSModel  # noqa: E402
from reelrec.pipeline import (candidate_tag, evaluate_models, load_stage,  # noqa: E402
                              paired_table, save_per_user)
from reelrec.plotting import group_bars, model_bars  # noqa: E402

PARAMS_PATH = C.RESULTS_DIR / "als_params.json"
LABELS = {"pop_recent": "Popularity (last week)", "als_likes": "ALS: likes",
          "als_watch": "ALS: watch time", "als_likes_watch": "ALS: likes + watch time",
          "als_all_signals": "ALS: all signals"}
GROUP_LABELS = {True: "liked_before", False: "never_liked"}


def als_params(variant: str) -> dict:
    params = dict(C.ALS_PARAMS)
    if PARAMS_PATH.exists():
        params.update(load_json(PARAMS_PATH).get(variant, {}))
    return params


def tune(st, variants):
    """Pick alpha per variant on validation (primary relevance)."""
    pop = st.fallback()
    rows, best = [], load_json(PARAMS_PATH) if PARAMS_PATH.exists() else {}
    for v in variants:
        signal = st.signal(v)
        for a in C.ALS_ALPHA_GRID:
            m = ALSModel(**{**C.ALS_PARAMS, "alpha": a}).fit(signal)
            s, _ = evaluate(v, m, st.split, st.truth[C.PRIMARY_RELEVANCE], st.seen, fallback=pop)
            rows.append({"variant": v, "alpha": a, "ndcg@10": s["ndcg@10"]})
            log.info(f"  tune {v:<12} alpha={a:<5} NDCG@10={s['ndcg@10']:.4f}")
        t = pd.DataFrame(rows)
        best[v] = {"alpha": float(t.loc[t[t["variant"] == v]["ndcg@10"].idxmax(), "alpha"])}
    pd.DataFrame(rows).to_csv(C.TABLES_DIR / "als_tuning.csv", index=False)
    save_json(best, PARAMS_PATH)
    log.info(f"Best ALS params: {best}")


def group_means(per_user: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (stage, rel, grp, model), g in per_user.groupby(["stage", "relevance", "group", "model"]):
        lo, hi = bootstrap_ci(g["ndcg"].to_numpy())
        rows.append({"stage": stage, "relevance": rel, "group": grp, "model": model,
                     "users": len(g), "ndcg@10": g["ndcg"].mean(), "ndcg_ci_low": lo,
                     "ndcg_ci_high": hi})
    return pd.DataFrame(rows)


def main(variants, do_tune, all_candidates):
    tag = candidate_tag(all_candidates)
    C.ensure_dirs()
    df = load_interactions()
    tables, per_users, timings = [], [], {}
    for stage in ("val", "test"):
        st = load_stage(stage, df)
        if stage == "val" and do_tune:
            with timer("tuning", timings):
                tune(st, variants)
        pop = st.fallback()
        models = {"pop_recent": pop}
        for v in variants:
            with timer(f"[{stage}] fit als_{v}", timings):
                models[f"als_{v}"] = ALSModel(**als_params(v)).fit(st.signal(v))
        liked_before = np.diff(st.signal("likes").indptr) > 0
        for rel in C.RELEVANCE_DEFS:
            log.info(f"[{stage}] relevance = {rel}")
            table, pu = evaluate_models(models, st, rel, fallback=pop)
            pu["group"] = pd.Series(liked_before[pu["uidx"].to_numpy()]).map(GROUP_LABELS).to_numpy()
            tables.append(table)
            per_users.append(pu)

    out = pd.concat(tables, ignore_index=True)
    out.to_csv(C.TABLES_DIR / f"signal_comparison{tag}.csv", index=False)
    per_user = pd.concat(per_users, ignore_index=True)
    save_per_user(per_user, f"signal_comparison{tag}")

    pairs = [(f"als_{v}", "als_likes") for v in variants if v != "likes"]
    pairs += [(f"als_{v}", "pop_recent") for v in variants]
    paired = paired_table(per_user, pairs)
    paired.to_csv(C.TABLES_DIR / f"signal_comparison_paired{tag}.csv", index=False)

    by_group = group_means(per_user)
    by_group.to_csv(C.TABLES_DIR / f"signal_comparison_by_group{tag}.csv", index=False)
    group_paired = paired_table(per_user, pairs, by=("stage", "relevance", "group"))
    group_paired.to_csv(C.TABLES_DIR / f"signal_comparison_by_group_paired{tag}.csv", index=False)

    for rel in C.RELEVANCE_DEFS:
        t = out[(out["stage"] == "test") & (out["relevance"] == rel)]
        model_bars(t, C.FIGURES_DIR / f"signal_comparison_{rel}{tag}.png",
                   baselines=("pop_recent",), labels=LABELS,
                   title=f"Test NDCG@10 by training signal ({rel} relevance)")
        order = [m for m in ["pop_recent", "als_likes", "als_likes_watch"] if m in models]
        g = by_group[(by_group["stage"] == "test") & (by_group["relevance"] == rel)
                     & by_group["model"].isin(order)]
        group_bars(g, C.FIGURES_DIR / f"signal_by_group_{rel}{tag}.png", labels=LABELS, order=order,
                   title=f"Test NDCG@10 by user group ({rel} relevance)")

    cols = ["stage", "relevance", "model", "ndcg@10", "ndcg_ci_low", "ndcg_ci_high",
            "recall@10", "personalized_share"]
    print(out[cols].to_string(index=False, float_format="%.4f"))
    print("\nPaired NDCG@10 differences by user group (95% bootstrap CI):")
    print(group_paired[group_paired["reference"] == "als_likes"]
          .to_string(index=False, float_format="%.4f"))
    log.info(f"timings: {timings}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(C.SIGNAL_VARIANTS))
    p.add_argument("--tune", action="store_true", help="tune ALS alpha per variant on validation")
    p.add_argument("--all-candidates", action="store_true",
                   help="ablation: rank every video seen in history, not just recent ones")
    a = p.parse_args()
    main(a.variants, a.tune, a.all_candidates)
