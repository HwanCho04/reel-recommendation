"""End-to-end smoke test: every script runs on a tiny synthetic dataset."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_runs_on_toy_data(tmp_path):
    env = {**os.environ, "REELREC_DATA_DIR": str(tmp_path / "data"),
           "REELREC_RESULTS_DIR": str(tmp_path / "results")}
    steps = [["00_make_toy_data.py", "--out", str(tmp_path / "data"), "--users", "600", "--items", "800"],
             ["02_prepare_data.py"], ["03_eda.py"], ["04_popularity_baseline.py"],
             ["05_signal_comparison.py"], ["06_hybrid_comparison.py"],
             ["08_history_analysis.py"]]
    for step in steps:
        subprocess.run([sys.executable, str(ROOT / "scripts" / step[0]), *step[1:]],
                       env=env, check=True, capture_output=True)
    assert (tmp_path / "results" / "tables" / "model_comparison.csv").exists()
    assert (tmp_path / "results" / "tables" / "history_users.csv").exists()
