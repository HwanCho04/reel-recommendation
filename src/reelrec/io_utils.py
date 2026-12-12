"""Small I/O helpers: table read/write, JSON, logging, timing."""
from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd


def get_logger(name: str = "reelrec") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


log = get_logger()


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def write_table(df: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame as Parquet (falls back to pickle if pyarrow is missing)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _has_pyarrow():
        df.to_parquet(path, index=False)
        return path
    alt = path.with_suffix(".pkl")
    df.to_pickle(alt)
    return alt


def read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a table written by write_table (Parquet, or its pickle fallback)."""
    path = Path(path)
    if path.exists() and path.suffix == ".parquet":
        return pd.read_parquet(path, columns=columns)
    alt = path.with_suffix(".pkl")
    if alt.exists():
        df = pd.read_pickle(alt)
        return df[columns] if columns else df
    raise FileNotFoundError(path)


def list_tables(folder: Path) -> list[Path]:
    """All .parquet (or fallback .pkl) files in a folder, sorted by name."""
    folder = Path(folder)
    files = sorted(folder.glob("*.parquet"))
    return files or sorted(folder.glob("*.pkl"))


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def load_json(path: Path):
    return json.loads(Path(path).read_text())


@contextmanager
def timer(label: str, store: dict | None = None):
    start = time.perf_counter()
    yield
    secs = time.perf_counter() - start
    log.info(f"{label}: {secs:.1f}s")
    if store is not None:
        store[label] = round(secs, 2)
