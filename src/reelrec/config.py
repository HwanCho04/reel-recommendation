"""Central configuration: paths, dataset layout, and experiment settings.

Every script imports from here, so changing a setting in one place changes it
everywhere. Paths can be redirected with the REELREC_DATA_DIR environment
variable (used by the toy-data smoke test).
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("REELREC_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = Path(os.environ.get("REELREC_RESULTS_DIR", PROJECT_ROOT / "results"))
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
PER_USER_DIR = RESULTS_DIR / "per_user"

# --------------------------------------------------------------------------
# Dataset (VK-LSVD on Hugging Face)
# --------------------------------------------------------------------------
HF_REPO_ID = "deepvk/VK-LSVD"
SUBSET = "ur0.01_ir0.01"
SUBSET_DIR = RAW_DIR / "subsamples" / SUBSET          # train/ validation/ test/
ITEMS_METADATA_PATH = RAW_DIR / "metadata" / "items_metadata.parquet"
EMBEDDINGS_NPZ_PATH = RAW_DIR / "metadata" / "item_embeddings.npz"

# Global temporal split used by the dataset authors (weeks are 0-indexed).
# Train = weeks 0-24, validation = week 25, test = week 26.
SPLIT_FOLDERS = {"train": "train", "val": "validation", "test": "test"}

# Feedback columns in the interaction files.
FLAG_COLS = ["like", "dislike", "share", "bookmark", "click_on_author", "open_comments"]

# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------
SEED = 42
# None = use every user in the subset (~90k; the subset is only ~26 MB, so this
# is cheap). Set e.g. 10_000 to work on a random sample of users instead.
N_USERS: int | None = None

# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------
# A view only counts as a watch-time positive when the user watched at least
# this fraction of the video. Shorter views are treated as skips.
WATCH_MIN_RATIO = 0.5
# Watch ratio is capped (rewatches can push it above 1).
WATCH_RATIO_CAP = 1.0

# Training-signal definitions compared in the engagement experiment.
# Each maps a signal name to its weight; the per-(user, video) signal is the
# weighted sum. A dislike always zeroes the pair out.
SIGNAL_VARIANTS: dict[str, dict[str, float]] = {
    "likes": {"like": 1.0},
    "watch": {"watch": 1.0},
    "likes_watch": {"like": 1.0, "watch": 1.0},
    "all_signals": {"like": 1.0, "watch": 1.0, "share": 1.0, "bookmark": 1.0},
}

# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
K = 10
# Relevance labels for held-out interactions. Every model is scored against the
# SAME labels, so training signals can be compared fairly.
#   explicit : like OR share OR bookmark (and no dislike)
#   engaged  : explicit OR watched the full video (and no dislike)
RELEVANCE_DEFS = ("explicit", "engaged")
PRIMARY_RELEVANCE = "explicit"
ENGAGED_MIN_RATIO = 1.0
# Videos a user already saw in training are removed from both the candidate
# list and the ground truth (we evaluate discovery of new videos).
EXCLUDE_SEEN = True
# Only recommend videos still "in circulation": viewed at least once in the
# last N weeks of history. Applied identically to every model. None = every
# video seen in history (run scripts with --all-candidates for this ablation).
CANDIDATE_RECENT_WEEKS: int | None = 1
N_BOOTSTRAP = 1000
SCORE_BATCH_SIZE = 1024           # users scored per batch

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
POP_RECENT_WEEKS = 1              # "recent popularity" window
# Recent popularity is both the reference baseline and the fallback ranking for
# users a model cannot personalize.

ALS_PARAMS = {
    "factors": 64,
    "reg": 0.1,
    "alpha": 20.0,                # confidence = 1 + alpha * signal
    "iterations": 15,
    "cg_steps": 3,
}
# Small grid searched on validation when scripts run with --tune.
ALS_ALPHA_GRID = [1.0, 5.0, 20.0, 50.0]

# Signal used by the content and hybrid models (set after the signal experiment).
HYBRID_SIGNAL = "likes_watch"
HYBRID_ALPHA_GRID = [round(a * 0.1, 1) for a in range(11)]   # 0.0 ... 1.0


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, PER_USER_DIR):
        d.mkdir(parents=True, exist_ok=True)
