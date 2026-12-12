"""Implicit-feedback ALS collaborative filtering (Hu, Koren & Volinsky, 2008).

Objective:
    min  sum_{u,i} c_ui (p_ui - x_u . y_i)^2 + reg (|X|^2 + |Y|^2)
with preference p_ui = 1 if the user engaged with the video (signal > 0) else 0,
and confidence c_ui = 1 + alpha * signal_ui.

Each half-step solves (Y^T C_u Y + reg I) x_u = Y^T C_u p_u for all users at
once with a few conjugate-gradient steps (as in Takacs et al., 2011, and the
`implicit` library). Using Y^T C_u Y = Y^T Y + Y^T (C_u - I) Y, each CG
mat-vec only touches the observed entries, so the whole update is a handful
of dense and sparse matrix products: no per-user Python loop.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..io_utils import log


def _rowwise_dot(A, B, rows, cols, chunk=500_000):
    out = np.empty(len(rows), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        e = s + chunk
        out[s:e] = np.einsum("ij,ij->i", A[rows[s:e]], B[cols[s:e]])
    return out


def _cg_update(X, Y, Cm1: sp.csr_matrix, rows, reg: float, steps: int):
    """Update every row of X given fixed Y. Cm1 holds alpha * signal (= c - 1)."""
    f = X.shape[1]
    YtY = Y.T @ Y + reg * np.eye(f, dtype=np.float32)
    cols, conf_m1 = Cm1.indices, Cm1.data

    def matvec(V):
        d = _rowwise_dot(V, Y, rows, cols) * conf_m1
        S = sp.csr_matrix((d, cols, Cm1.indptr), shape=Cm1.shape)
        return V @ YtY + S @ Y

    # b_u = sum over observed i of c_ui * y_i
    C = sp.csr_matrix((conf_m1 + 1.0, cols, Cm1.indptr), shape=Cm1.shape)
    r = C @ Y - matvec(X)
    p = r.copy()
    rs = np.einsum("ij,ij->i", r, r)
    for _ in range(steps):
        Ap = matvec(p)
        denom = np.einsum("ij,ij->i", p, Ap)
        a = np.divide(rs, denom, out=np.zeros_like(rs), where=denom > 1e-12)
        X += a[:, None] * p
        r -= a[:, None] * Ap
        rs_new = np.einsum("ij,ij->i", r, r)
        beta = np.divide(rs_new, rs, out=np.zeros_like(rs), where=rs > 1e-12)
        p = r + beta[:, None] * p
        rs = rs_new
    return X


class ALSModel:
    def __init__(self, factors: int = 64, reg: float = 0.1, alpha: float = 20.0,
                 iterations: int = 15, cg_steps: int = 3, seed: int = 42):
        self.factors, self.reg, self.alpha = factors, reg, alpha
        self.iterations, self.cg_steps, self.seed = iterations, cg_steps, seed
        self.user_factors = self.item_factors = None
        self.has_signal = None

    def fit(self, signal: sp.csr_matrix, verbose: bool = False) -> "ALSModel":
        """signal: users x videos CSR of positive engagement strength."""
        Cui = (signal * self.alpha).astype(np.float32).tocsr()
        Cui.sort_indices()
        Ciu = Cui.T.tocsr()
        Ciu.sort_indices()
        u_rows = np.repeat(np.arange(Cui.shape[0]), np.diff(Cui.indptr))
        i_rows = np.repeat(np.arange(Ciu.shape[0]), np.diff(Ciu.indptr))

        rng = np.random.default_rng(self.seed)
        X = (rng.standard_normal((Cui.shape[0], self.factors)) * 0.01).astype(np.float32)
        Y = (rng.standard_normal((Cui.shape[1], self.factors)) * 0.01).astype(np.float32)
        for it in range(self.iterations):
            X = _cg_update(X, Y, Cui, u_rows, self.reg, self.cg_steps)
            Y = _cg_update(Y, X, Ciu, i_rows, self.reg, self.cg_steps)
            if verbose:
                log.info(f"  ALS iteration {it + 1}/{self.iterations}")
        self.user_factors, self.item_factors = X, Y
        self.has_signal = np.diff(Cui.indptr) > 0
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_factors[users] @ self.item_factors.T
