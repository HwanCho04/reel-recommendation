"""Ranking metrics against hand-computed values."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec.evaluation import per_user_metrics  # noqa: E402


def test_perfect_and_partial_ranking():
    topk = np.array([[5, 7, 1, 2, 3, 4, 6, 8, 9, 10],
                     [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]])
    truth = {0: np.array([5, 7]), 1: np.array([0, 99])}
    m = per_user_metrics(topk, np.array([0, 1]), truth, k=10).set_index("uidx")
    assert np.isclose(m.loc[0, "ndcg"], 1.0)
    assert np.isclose(m.loc[0, "recall"], 1.0)
    assert np.isclose(m.loc[0, "precision"], 0.2)
    # user 1: one hit at rank 10 out of 2 relevant
    idcg = 1 + 1 / np.log2(3)
    assert np.isclose(m.loc[1, "ndcg"], (1 / np.log2(11)) / idcg)
    assert np.isclose(m.loc[1, "recall"], 0.5)
