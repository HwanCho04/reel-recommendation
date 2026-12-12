"""ALS conjugate-gradient update must match the exact closed-form solve."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reelrec.models.als import ALSModel, _cg_update  # noqa: E402


def _exact_user_update(Y, Cm1, reg):
    f = Y.shape[1]
    X = np.zeros((Cm1.shape[0], f))
    for u in range(Cm1.shape[0]):
        row = Cm1.getrow(u)
        c = np.ones(Y.shape[0]); c[row.indices] += row.data
        p = np.zeros(Y.shape[0]); p[row.indices] = 1
        A = Y.T @ (c[:, None] * Y) + reg * np.eye(f)
        X[u] = np.linalg.solve(A, Y.T @ (c * p))
    return X


def test_cg_matches_exact_solve():
    rng = np.random.default_rng(0)
    signal = sp.random(30, 40, density=0.2, random_state=1, format="csr", dtype=np.float32)
    Cm1 = (signal * 5).tocsr()
    Y = rng.standard_normal((40, 6)).astype(np.float32)
    rows = np.repeat(np.arange(30), np.diff(Cm1.indptr))
    X = _cg_update(np.zeros((30, 6), np.float32), Y, Cm1, rows, reg=0.1, steps=6)
    np.testing.assert_allclose(X, _exact_user_update(Y, Cm1, 0.1), rtol=1e-3, atol=1e-4)


def test_als_ranks_observed_items_higher():
    rng = np.random.default_rng(0)
    # two user groups that like disjoint item blocks
    rows, cols = [], []
    for u in range(40):
        block = range(0, 20) if u < 20 else range(20, 40)
        for i in rng.choice(list(block), 8, replace=False):
            rows.append(u); cols.append(i)
    m = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(40, 40))
    model = ALSModel(factors=8, iterations=10, alpha=10).fit(m)
    s = model.score(np.arange(40))
    assert s[:20, :20].mean() > s[:20, 20:].mean()
    assert s[20:, 20:].mean() > s[20:, :20].mean()
