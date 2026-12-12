"""Download the VK-LSVD ur0.01_ir0.01 subset and the metadata it needs.

Downloads (into data/raw/, mirroring the Hugging Face repo layout):
    subsamples/ur0.01_ir0.01/{train,validation,test}/week_XX.parquet   ~26 MB
    metadata/items_metadata.parquet                                     ~156 MB
    metadata/item_embeddings.npz                                        ~2.4 GB

The embeddings are only needed for the content-based and hybrid models, so
you can start with --skip-embeddings and fetch them later.

Usage:
    python scripts/01_download_data.py [--skip-embeddings]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec import config as C  # noqa: E402
from reelrec.io_utils import log  # noqa: E402


def main(skip_embeddings: bool):
    from huggingface_hub import snapshot_download

    C.ensure_dirs()
    patterns = [f"subsamples/{C.SUBSET}/*", "metadata/items_metadata.parquet"]
    if not skip_embeddings:
        patterns.append("metadata/item_embeddings.npz")
    log.info(f"Downloading {patterns} from {C.HF_REPO_ID} ...")
    snapshot_download(repo_id=C.HF_REPO_ID, repo_type="dataset",
                      allow_patterns=patterns, local_dir=C.RAW_DIR)
    for p in sorted(C.SUBSET_DIR.rglob("*.parquet")):
        log.info(f"  {p.relative_to(C.RAW_DIR)}  ({p.stat().st_size / 1e6:.1f} MB)")
    log.info("Done.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-embeddings", action="store_true")
    main(p.parse_args().skip_embeddings)
