# -*- coding: utf-8 -*-
"""MCDM: TOPSIS, trọng số Entropy, chuẩn hóa min-max, AHP đơn giản."""
import numpy as np


def minmax_norm(x, benefit=True):
    x = np.asarray(x, dtype=float)
    rng = x.max() - x.min()
    if rng == 0:
        return np.ones_like(x) * 0.5
    return (x - x.min()) / rng if benefit else (x.max() - x) / rng


def topsis(X, w, benefit_mask):
    """TOPSIS chuẩn (chuẩn hóa vector). Trả về (C*, S+, S-)."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    R = X / np.sqrt((X ** 2).sum(axis=0))
    V = R * w
    A_pos = np.where(benefit_mask, V.max(axis=0), V.min(axis=0))
    A_neg = np.where(benefit_mask, V.min(axis=0), V.max(axis=0))
    S_pos = np.sqrt(((V - A_pos) ** 2).sum(axis=1))
    S_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))
    C = S_neg / (S_pos + S_neg)
    return C, S_pos, S_neg


def entropy_weights(X):
    """Trọng số khách quan theo phương pháp Entropy (Shannon)."""
    X = np.asarray(X, dtype=float)
    X = X - X.min(axis=0) + 1e-9          # dịch dương để lấy log an toàn
    P = X / X.sum(axis=0)
    k = 1.0 / np.log(X.shape[0])
    E = -k * (P * np.log(P + 1e-12)).sum(axis=0)
    d = 1.0 - E
    return d / d.sum()


def ahp_weights(M):
    """AHP: vector riêng chính + chỉ số nhất quán CR (RI Saaty)."""
    M = np.asarray(M, dtype=float)
    n = M.shape[0]
    vals, vecs = np.linalg.eig(M)
    i = int(np.argmax(vals.real))
    w = np.abs(vecs[:, i].real)
    w = w / w.sum()
    lam = vals[i].real
    CI = (lam - n) / (n - 1)
    RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}[n]
    CR = CI / RI if RI > 0 else 0.0
    return w, lam, CR
