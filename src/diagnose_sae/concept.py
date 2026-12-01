"""The concept subspace C: class-contrast directions and their orthonormal basis.

Used by every rung that needs gold labels: stability (perceive), transmission
(deliver), the concept swap (decide). C is always fitted on the training
part of a fold and applied held out.
"""
from __future__ import annotations

import numpy as np

SVD_TOL = 1e-3


def contrasts(A: np.ndarray, labels: list, multi: bool, min_side: int = 5):
    """Class-contrast directions (rows) from activations A (n, d).

    Single-label: class means minus their grand mean (K rows, rank K - 1).
    Multi-label: for each label with at least `min_side` documents on both sides,
    mean of documents carrying it minus mean of the rest. None if no label qualifies."""
    if multi:
        cls = sorted({c for l in labels for c in l})
        dirs = []
        for c in cls:
            m = np.array([c in l for l in labels])
            if m.sum() >= min_side and (~m).sum() >= min_side:
                dirs.append(A[m].mean(0) - A[~m].mean(0))
        return np.stack(dirs) if dirs else None
    cls = sorted(set(labels))
    mus = np.stack([A[np.array(labels) == c].mean(0) for c in cls])
    return mus - mus.mean(0)


BORROW_LAMBDA = 5.0


def indicator(labels: list, classes: list, multi: bool) -> np.ndarray:
    """(n, K) 0/1 matrix: document i carries class k."""
    return np.array([[(c in lb) if multi else (lb == c) for c in classes] for lb in labels], dtype=float)


def class_stats(A: np.ndarray, Y: np.ndarray, multi: bool):
    """Per-class contrasts on one group's training rows: D (K, d) and n (K,).

    The formulas of `contrasts`: single-label, class mean minus the mean of the class means present
    here; multi-label, mean with the class minus mean without, and n is the smaller side. Rows
    with n = 0 are NaN."""
    cnt = Y.sum(0)
    S = Y.T @ A
    with np.errstate(invalid="ignore", divide="ignore"):
        if multi:
            neg = len(A) - cnt
            D = S / cnt[:, None] - (A.sum(0)[None] - S) / neg[:, None]
            n = np.minimum(cnt, neg)
        else:
            mu = S / cnt[:, None]
            D = np.full_like(mu, np.nan)
            pres = cnt > 0
            D[pres] = mu[pres] - mu[pres].mean(0)
            n = cnt
    D[n == 0] = np.nan
    return D, n


def borrowed_contrasts(stats: dict, target, multi: bool, keep=None, lam: float = BORROW_LAMBDA,
                       min_side: int = 5):
    """Class contrasts for one group (a language), partially pooled with the other groups.

    A single language has few documents per class, so its own contrast is noisy. Each class's
    contrast is shrunk toward the other languages' (weighted by their n):

        d~_c = (n_c d_c[target] + lam d_c[others]) / (n_c + lam).

    stats: {group: class_stats(...)} on the training part of ONE fold, all over the same class
    list. A class the target has no training document for takes the others' contrast; a class
    nobody else has enough of (sum n < min_side) keeps the target's own under `contrasts`' rule.
    lam = 0 is exactly `contrasts`. Single-label rows are re-centred to sum to zero, so the rank
    stays K - 1. `keep`: classes to consider. Returns (rows (r, d), class indices)."""
    Dt, nt = stats[target]
    K = len(nt)
    keep = np.ones(K, bool) if keep is None else np.asarray(keep, bool)
    if lam == 0:
        idx = np.where(keep & ((nt >= min_side) if multi else (nt > 0)))[0]
        return Dt[idx], idx
    num, den = np.zeros_like(Dt), np.zeros(K)
    for g, (D, n) in stats.items():
        if g == target:
            continue
        ok = n > 0
        num[ok] += n[ok, None] * D[ok]
        den[ok] += n[ok]
    rows, idx = [], []
    for c in np.where(keep)[0]:
        own, other = nt[c] > 0, den[c] >= min_side
        if own and other:
            rows.append((nt[c] * Dt[c] + lam * num[c] / den[c]) / (nt[c] + lam))
        elif other:
            rows.append(num[c] / den[c])
        elif own and (nt[c] >= min_side or not multi):
            rows.append(Dt[c])
        else:
            continue
        idx.append(c)
    rows = np.array(rows) if rows else np.zeros((0, Dt.shape[1]))
    if not multi and len(rows):
        rows = rows - rows.mean(0)
    return rows, np.array(idx, int)


def basis(U: np.ndarray, rank: int | None = None) -> np.ndarray:
    """Orthonormal basis (d, r) of the row space of U, columns ordered by singular
    value, in U's dtype. Rows are normalised first. rank=None keeps singular values
    >= SVD_TOL * the largest; otherwise the top `rank`. SVD, never QR."""
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    _, s, Vt = np.linalg.svd(U, full_matrices=False)
    r = int((s >= SVD_TOL * s[0]).sum()) if rank is None else min(rank, len(s))
    return Vt[:r].T
