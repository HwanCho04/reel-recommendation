"""Shared steps used by the experiment scripts."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config as C
from .data import SplitData, build_split, load_interactions
from .evaluation import evaluate, paired_difference, summary_with_ci
from .features import aggregate_pairs, build_ground_truth, seen_matrix, signal_matrix
from .io_utils import load_json, log, write_table
from .models.als import ALSModel
from .models.content import ContentModel, align_embeddings
from .models.popularity import PopularityModel


@dataclass
class Stage:
    split: SplitData
    pairs: pd.DataFrame
    seen: sp.csr_matrix
    truth: dict = field(default_factory=dict)       # relevance def -> {uidx: items}
    truth_stats: dict = field(default_factory=dict)

    def signal(self, variant: str) -> sp.csr_matrix:
        return signal_matrix(self.pairs, self.split, variant)

    def fallback(self) -> PopularityModel:
        """Recent popularity: the reference baseline and the ranking used for
        users a model cannot personalize."""
        return PopularityModel("positive", recent_weeks=C.POP_RECENT_WEEKS).fit(
            self.split.train, self.pairs, self.split.n_items)


def candidate_tag(all_candidates: bool) -> str:
    """Switch the candidate filter off for the ablation; returns a filename suffix."""
    if all_candidates:
        C.CANDIDATE_RECENT_WEEKS = None
        return "_all_candidates"
    return ""


def load_stage(stage: str, interactions: pd.DataFrame | None = None) -> Stage:
    df = load_interactions() if interactions is None else interactions
    split = build_split(df, stage)
    pairs = aggregate_pairs(split.train)
    seen = seen_matrix(pairs, split)
    st = Stage(split, pairs, seen)
    for rel in C.RELEVANCE_DEFS:
        truth, stats = build_ground_truth(split, seen, rel)
        stats["candidate_videos"] = split.n_candidates
        stats["catalog_videos"] = split.n_items
        if split.candidates is not None and truth:
            items = np.concatenate(list(truth.values()))
            stats["eval_pairs_outside_candidates"] = int((~split.candidates[items]).sum())
        else:
            stats["eval_pairs_outside_candidates"] = 0
        st.truth[rel], st.truth_stats[rel] = truth, stats
        log.info(f"[{stage}] relevance={rel}: {stats['eval_users']:,} eval users, "
                 f"{stats['eval_pairs']:,} relevant pairs, "
                 f"{stats['relevant_rows_cold_item']:,} rows on cold videos excluded, "
                 f"{stats['eval_pairs_outside_candidates']:,} pairs outside candidates")
    log.info(f"[{stage}] history: {split.n_users:,} users x {split.n_items:,} videos "
             f"({split.n_candidates:,} candidates), {len(pairs):,} user-video pairs")
    return st


def stats_table(stages: list[Stage]) -> pd.DataFrame:
    rows = [{"stage": st.split.stage, **s} for st in stages for s in st.truth_stats.values()]
    t = pd.DataFrame(rows)
    t["cold_video_share_of_relevant_rows"] = (
        t["relevant_rows_cold_item"] / t["relevant_rows"].clip(lower=1)).round(4)
    t["outside_candidates_share_of_eval_pairs"] = (
        t["eval_pairs_outside_candidates"] / t["eval_pairs"].clip(lower=1)).round(4)
    return t


def evaluate_models(models: dict, st: Stage, relevance: str, fallback=None,
                    item_emb: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate several models on identical users/labels. Returns (summary, per_user)."""
    summaries, per_user = [], []
    for name, model in models.items():
        s, pu = evaluate(name, model, st.split, st.truth[relevance], st.seen,
                         fallback=fallback, item_emb=item_emb)
        summaries.append(s)
        per_user.append(pu)
        log.info(f"  {name:<22} NDCG@{C.K}={s[f'ndcg@{C.K}']:.4f}  "
                 f"Recall@{C.K}={s[f'recall@{C.K}']:.4f}")
    per_user = pd.concat(per_user, ignore_index=True)
    table = summary_with_ci(summaries, per_user)
    table.insert(0, "relevance", relevance)
    table.insert(0, "stage", st.split.stage)
    per_user.insert(0, "relevance", relevance)
    per_user.insert(0, "stage", st.split.stage)
    return table, per_user


def paired_table(per_user: pd.DataFrame, pairs: list[tuple[str, str]],
                 by: tuple[str, ...] = ("stage", "relevance")) -> pd.DataFrame:
    rows = []
    for keys, g in per_user.groupby(list(by)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for model, ref in pairs:
            if {model, ref} <= set(g["model"]):
                rows.append({**dict(zip(by, keys)), "users": g["uidx"].nunique(),
                             **paired_difference(g, model, ref, "ndcg")})
    return pd.DataFrame(rows)


def save_per_user(per_user: pd.DataFrame, name: str) -> None:
    write_table(per_user, C.PER_USER_DIR / f"{name}.parquet")


def fit_components(st: Stage, signal_name: str, emb_ids: np.ndarray, emb: np.ndarray):
    """Fit popularity, ALS (tuned params if saved) and the content model for one stage."""
    params = dict(C.ALS_PARAMS)
    params_path = C.RESULTS_DIR / "als_params.json"
    if params_path.exists():
        params.update(load_json(params_path).get(signal_name, {}))
    signal = st.signal(signal_name)
    item_emb = align_embeddings(st.split.item_ids, emb_ids, emb)
    log.info(f"[{st.split.stage}] {np.isfinite(item_emb[:, 0]).mean():.1%} of catalog videos have embeddings")
    pop = st.fallback()
    als = ALSModel(**params).fit(signal)
    content = ContentModel().fit(signal, item_emb)
    return pop, als, content, item_emb
