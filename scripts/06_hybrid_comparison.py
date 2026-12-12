"""Experiment 2: popularity vs collaborative filtering vs content-based vs hybrid.

    1. Validation week: fit ALS (CF) and the content model on the training
       weeks, then sweep the hybrid weight alpha in [0, 1] and keep the best.
    2. Test week: refit both on train + validation and compare all four models
       on identical users and labels, with bootstrap CIs and paired differences.

The training signal for CF and content profiles is config.HYBRID_SIGNAL
(override with --signal); ALS uses the tuned parameters from
05_signal_comparison.py --tune when available.

Outputs
    results/tables/hybrid_alpha_sweep.csv, results/figures/hybrid_alpha_sweep.png
    results/tables/model_comparison.csv, results/tables/model_comparison_paired.csv
    results/figures/model_comparison_<relevance>.png
    results/hybrid_params.json

Recent popularity (last week) is the reference baseline and the fallback for
users without signal. Outputs get the suffix _all_candidates with --all-candidates.

Usage:
    python scripts/06_hybrid_comparison.py [--signal likes_watch] [--all-candidates]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec import config as C  # noqa: E402
from reelrec.data import load_embeddings, load_interactions  # noqa: E402
from reelrec.io_utils import log, save_json, timer  # noqa: E402
from reelrec.models.hybrid import HybridModel  # noqa: E402
from reelrec.pipeline import (candidate_tag, evaluate_models, fit_components,  # noqa: E402
                              load_stage, paired_table, save_per_user)  # noqa: E402
from reelrec.plotting import alpha_sweep, model_bars  # noqa: E402

LABELS = {"pop_recent": "Popularity (last week)", "als": "Collaborative (ALS)",
          "content": "Content-based", "hybrid": "Hybrid"}


def main(signal_name, all_candidates):
    tag = candidate_tag(all_candidates)
    C.ensure_dirs()
    df = load_interactions()
    emb_ids, emb = load_embeddings()
    timings = {}

    # ---- 1. tune alpha on validation --------------------------------------
    st = load_stage("val", df)
    with timer("[val] fit components", timings):
        pop, als, content, item_emb = fit_components(st, signal_name, emb_ids, emb)
    hybrids = {f"hybrid_a{a:.1f}": HybridModel(als, content, a) for a in C.HYBRID_ALPHA_GRID}
    with timer("[val] alpha sweep", timings):
        sweep, _ = evaluate_models(hybrids, st, C.PRIMARY_RELEVANCE, fallback=pop)
    sweep.insert(3, "alpha", C.HYBRID_ALPHA_GRID)
    best_alpha = float(sweep.loc[sweep["ndcg@10"].idxmax(), "alpha"])
    sweep.to_csv(C.TABLES_DIR / f"hybrid_alpha_sweep{tag}.csv", index=False)
    alpha_sweep(sweep, C.FIGURES_DIR / f"hybrid_alpha_sweep{tag}.png", best_alpha)
    save_json({"signal": signal_name, "alpha": best_alpha}, C.RESULTS_DIR / f"hybrid_params{tag}.json")
    log.info(f"Best hybrid alpha on validation: {best_alpha}")

    # ---- 2. final comparison on test --------------------------------------
    st = load_stage("test", df)
    with timer("[test] fit components", timings):
        pop, als, content, item_emb = fit_components(st, signal_name, emb_ids, emb)
    models = {"pop_recent": pop, "als": als, "content": content,
              "hybrid": HybridModel(als, content, best_alpha)}
    tables, per_users = [], []
    for rel in C.RELEVANCE_DEFS:
        log.info(f"[test] relevance = {rel}")
        table, pu = evaluate_models(models, st, rel, fallback=pop, item_emb=item_emb)
        tables.append(table)
        per_users.append(pu)
    out = pd.concat(tables, ignore_index=True)
    out.insert(2, "signal", signal_name)
    out.to_csv(C.TABLES_DIR / f"model_comparison{tag}.csv", index=False)
    per_user = pd.concat(per_users, ignore_index=True)
    save_per_user(per_user, f"model_comparison{tag}")

    paired = paired_table(per_user, [("hybrid", "als"), ("hybrid", "content"),
                                     ("hybrid", "pop_recent"), ("als", "pop_recent"),
                                     ("content", "pop_recent")])
    paired.to_csv(C.TABLES_DIR / f"model_comparison_paired{tag}.csv", index=False)
    for rel in C.RELEVANCE_DEFS:
        model_bars(out[out["relevance"] == rel], C.FIGURES_DIR / f"model_comparison_{rel}{tag}.png",
                   baselines=("pop_recent",), labels=LABELS,
                   title=f"Test NDCG@10 by model ({rel} relevance)")

    cols = ["relevance", "model", "ndcg@10", "ndcg_ci_low", "ndcg_ci_high", "recall@10",
            "precision@10", "coverage", "diversity"]
    print(out[cols].to_string(index=False, float_format="%.4f"))
    print("\nPaired NDCG@10 differences (95% bootstrap CI):")
    print(paired.to_string(index=False, float_format="%.4f"))
    log.info(f"timings: {timings}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--signal", default=C.HYBRID_SIGNAL, choices=list(C.SIGNAL_VARIANTS))
    p.add_argument("--all-candidates", action="store_true",
                   help="ablation: rank every video seen in history, not just recent ones")
    a = p.parse_args()
    main(a.signal, a.all_candidates)
