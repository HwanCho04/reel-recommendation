"""Loading the raw VK-LSVD files and building chronological train/eval splits."""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .io_utils import list_tables, log, read_table

INTERACTION_DTYPES = {
    "user_id": "uint32",
    "item_id": "uint32",
    "timespent": "uint8",
}

PROCESSED_INTERACTIONS = C.PROCESSED_DIR / "interactions.parquet"
PROCESSED_ITEMS = C.PROCESSED_DIR / "items.parquet"
PROCESSED_EMB = C.PROCESSED_DIR / "item_embeddings.npz"


# --------------------------------------------------------------------------
# Raw files
# --------------------------------------------------------------------------
def _week_from_name(path: Path) -> int:
    m = re.search(r"week_(\d+)", path.name)
    if not m:
        raise ValueError(f"Cannot parse week number from {path.name}")
    return int(m.group(1))


def load_raw_split(split: str, subset_dir: Path = C.SUBSET_DIR) -> pd.DataFrame:
    """Load every weekly file of one split ('train', 'val' or 'test')."""
    folder = subset_dir / C.SPLIT_FOLDERS[split]
    files = list_tables(folder)
    if not files:
        raise FileNotFoundError(
            f"No interaction files in {folder}. Run scripts/01_download_data.py first."
        )
    frames = []
    for f in files:
        df = read_table(f)
        df["week"] = np.uint8(_week_from_name(f))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["split"] = split
    return df


def load_raw_interactions(subset_dir: Path = C.SUBSET_DIR) -> pd.DataFrame:
    """Train + validation + test interactions in one frame, with week and split columns.

    If the test folder is missing or has no feedback columns, falls back to a
    shifted split: last train week -> validation, validation week -> test.
    """
    train = load_raw_split("train", subset_dir)
    val = load_raw_split("val", subset_dir)
    try:
        test = load_raw_split("test", subset_dir)
        if not set(C.FLAG_COLS + ["timespent"]).issubset(test.columns):
            raise ValueError("test split has no feedback columns")
    except (FileNotFoundError, ValueError) as err:
        log.warning(f"Using shifted split ({err}): week 24 -> val, week 25 -> test")
        test = val.assign(split="test")
        last = train["week"].max()
        val = train[train["week"] == last].assign(split="val")
        train = train[train["week"] < last]
    return pd.concat([train, val, test], ignore_index=True)


# --------------------------------------------------------------------------
# Embeddings (2.4 GB .npz for all 19.6M videos -> keep only subset videos)
# --------------------------------------------------------------------------
def _read_npy_header(fh):
    fmt = np.lib.format
    major, _ = fmt.read_magic(fh)
    reader = fmt.read_array_header_1_0 if major == 1 else fmt.read_array_header_2_0
    return reader(fh)  # (shape, fortran_order, dtype)


def filter_embeddings(npz_path: Path, keep_ids: np.ndarray, chunk_rows: int = 1_000_000):
    """Stream the embeddings archive and return (item_ids, embeddings) for keep_ids.

    Reads the big embedding array in chunks so the full 19.6M x 64 matrix never
    has to sit in memory at once.
    """
    keep_ids = np.asarray(keep_ids)
    with zipfile.ZipFile(npz_path) as zf:
        names = zf.namelist()
        id_name = next(n for n in names if "id" in n.lower())
        emb_name = next(n for n in names if n != id_name)
        log.info(f"Embedding archive members: {names}")

        with zf.open(id_name) as fh:
            shape, fortran, dtype = _read_npy_header(fh)
            all_ids = np.frombuffer(fh.read(), dtype=dtype)[: int(np.prod(shape))]
        mask = np.isin(all_ids, keep_ids)
        log.info(f"Keeping {mask.sum():,} of {len(all_ids):,} embeddings")

        with zf.open(emb_name) as fh:
            shape, fortran, dtype = _read_npy_header(fh)
            if fortran or len(shape) != 2 or dtype.hasobject:
                log.warning("Unexpected embedding layout; loading the full array")
                arr = np.load(npz_path)[emb_name.removesuffix(".npy")]
                return all_ids[mask], np.asarray(arr[mask], dtype=np.float32)
            n_rows, dim = shape
            row_bytes = dim * dtype.itemsize
            out = []
            for start in range(0, n_rows, chunk_rows):
                stop = min(start + chunk_rows, n_rows)
                buf = fh.read((stop - start) * row_bytes)
                block = np.frombuffer(buf, dtype=dtype).reshape(stop - start, dim)
                sel = mask[start:stop]
                if sel.any():
                    out.append(block[sel].astype(np.float32))
    emb = np.vstack(out) if out else np.empty((0, dim), np.float32)
    return all_ids[mask], emb


# --------------------------------------------------------------------------
# Processed data
# --------------------------------------------------------------------------
def load_interactions() -> pd.DataFrame:
    return read_table(PROCESSED_INTERACTIONS)


def load_embeddings() -> tuple[np.ndarray, np.ndarray]:
    if not PROCESSED_EMB.exists():
        raise FileNotFoundError(
            f"{PROCESSED_EMB} not found. Download embeddings (01_download_data.py "
            "without --skip-embeddings) and rerun 02_prepare_data.py."
        )
    z = np.load(PROCESSED_EMB)
    return z["item_id"], z["embedding"].astype(np.float32)


@dataclass
class SplitData:
    """Everything a model and the evaluator need for one evaluation stage.

    stage='val'  : fit on train weeks,          evaluate on the validation week
    stage='test' : fit on train + validation,   evaluate on the test week
    """
    stage: str
    train: pd.DataFrame          # history the models may learn from
    eval: pd.DataFrame           # held-out week
    user_ids: np.ndarray         # index -> user_id  (users with any history)
    item_ids: np.ndarray         # index -> item_id  (catalog = videos seen in history)
    candidates: np.ndarray | None = None   # bool mask of recommendable videos (None = all)

    @property
    def n_candidates(self) -> int:
        return self.n_items if self.candidates is None else int(self.candidates.sum())

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)


def build_split(df: pd.DataFrame, stage: str) -> SplitData:
    if stage == "val":
        hist, held = df[df["split"] == "train"], df[df["split"] == "val"]
    elif stage == "test":
        hist, held = df[df["split"].isin(["train", "val"])], df[df["split"] == "test"]
    else:
        raise ValueError("stage must be 'val' or 'test'")

    user_ids = np.sort(hist["user_id"].unique())
    item_ids = np.sort(hist["item_id"].unique())
    hist = hist.assign(
        uidx=np.searchsorted(user_ids, hist["user_id"]).astype(np.int32),
        iidx=np.searchsorted(item_ids, hist["item_id"]).astype(np.int32),
    )
    # Map held-out rows to indices; -1 marks users/videos without history.
    u_pos = np.searchsorted(user_ids, held["user_id"]).clip(max=len(user_ids) - 1)
    i_pos = np.searchsorted(item_ids, held["item_id"]).clip(max=len(item_ids) - 1)
    held = held.assign(
        uidx=np.where(user_ids[u_pos] == held["user_id"].to_numpy(), u_pos, -1).astype(np.int32),
        iidx=np.where(item_ids[i_pos] == held["item_id"].to_numpy(), i_pos, -1).astype(np.int32),
    )
    candidates = None
    if C.CANDIDATE_RECENT_WEEKS:
        last = hist["week"].max()
        recent = hist.loc[hist["week"] > last - C.CANDIDATE_RECENT_WEEKS, "iidx"]
        candidates = np.zeros(len(item_ids), dtype=bool)
        candidates[recent.to_numpy()] = True
    return SplitData(stage, hist.reset_index(drop=True), held.reset_index(drop=True),
                     user_ids, item_ids, candidates)
