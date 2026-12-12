"""Experiment 0: non-personalized popularity baselines.

Models
    pop_views     most-viewed videos in history
    pop_positive  most positively-engaged videos (like/share/bookmark/watch>=threshold)
    pop_recent    pop_positive restricted to the last POP_RECENT_WEEKS week(s)

Outputs
    results/tables/popularity_baseline.csv
    results/tables/eval_set_stats.csv   eval users, cold-video and candidate counts
    results/per_user/popularity_baseline.parquet

Usage:
    python scripts/04_popularity_baseline.py [--all-candidates]
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec import config as C  # noqa: E402
from reelrec.data import load_interactions  # noqa: E402
from reelrec.io_utils import log  # noqa: E402
from reelrec.models.popularity import PopularityModel  # noqa: E402
from reelrec.pipeline import (candidate_tag, evaluate_models, load_stage, save_per_user,
                              stats_table)  # noqa: E402


def build_models(st):
    n = st.split.n_items
    h, p = st.split.train, st.pairs
    return {
        "pop_views": PopularityModel("views").fit(h, p, n),
        "pop_positive": PopularityModel("positive").fit(h, p, n),
        "pop_recent": PopularityModel("positive", recent_weeks=C.POP_RECENT_WEEKS).fit(h, p, n),
    }


def main(all_candidates: bool):
    tag = candidate_tag(all_candidates)
    C.ensure_dirs()
    df = load_interactions()
    tables, per_users, stages = [], [], []
    for stage in ("val", "test"):
        st = load_stage(stage, df)
        stages.append(st)
        t0 = time.perf_counter()
        models = build_models(st)
        fit_secs = time.perf_counter() - t0
        for rel in C.RELEVANCE_DEFS:
            log.info(f"[{stage}] relevance = {rel}")
            t1 = time.perf_counter()
            table, pu = evaluate_models(models, st, rel)
            table["fit_eval_seconds"] = round(fit_secs + time.perf_counter() - t1, 2)
            tables.append(table)
            per_users.append(pu)
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(C.TABLES_DIR / f"popularity_baseline{tag}.csv", index=False)
    save_per_user(pd.concat(per_users, ignore_index=True), f"popularity_baseline{tag}")
    stats = stats_table(stages)
    stats.to_csv(C.TABLES_DIR / f"eval_set_stats{tag}.csv", index=False)
    print(stats.to_string(index=False))
    cols = ["stage", "relevance", "model", "users", "ndcg@10", "ndcg_ci_low", "ndcg_ci_high",
            "recall@10", "coverage", "fit_eval_seconds"]
    print(out[cols].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--all-candidates", action="store_true",
                   help="ablation: rank every video seen in history, not just recent ones")
    main(p.parse_args().all_candidates)
