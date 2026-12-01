"""Cross-validation folds and confound removal.

Folds are given as amatrix: in shape (n_documents, n_repeats), values 0..n_splits-1).
For span-level tasks, give every span its article's assignment, so no article is split
between training and held-out.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np


def iter_folds(assign: np.ndarray, n_splits: int = 4) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train mask, held-out mask) for every repeat and split, repeat-major."""
    assign = np.asarray(assign)
    if assign.ndim == 1:
        assign = assign[:, None]
    for r in range(assign.shape[1]):
        for s in range(n_splits):
            ho = assign[:, r] == s
            yield ~ho, ho


def residualise(A: np.ndarray, groups=None, covariates=None) -> np.ndarray:
    """Remove from A (n, D) what an intercept, one indicator per group (for example the
    document's language) and the given covariates (for example log length) explain,
    by least squares. Label-free, so it can be fitted on all documents at once."""
    cols = [np.ones(len(A))]
    for c in (covariates or []):
        cols.append(np.asarray(c, dtype=float))
    if groups is not None:
        groups = np.asarray(groups)
        for g in sorted(set(groups.tolist())):
            cols.append((groups == g).astype(float))
    X = np.stack(cols, 1)
    beta, *_ = np.linalg.lstsq(X, A, rcond=None)
    return A - X @ beta


def make_folds(labels: list, n_splits: int = 4, n_repeats: int = 3, seed: int = 0,
               groups=None) -> np.ndarray:
    """Assignment matrix (n, n_repeats) for new data: stratified on the label (for a
    multi-label item, its rarest label), repeated with different seeds. With `groups`
    (for example the article of each span), items of one group always share a split.
    Labels occurring fewer than n_splits times are pooled into one stratum."""
    import warnings
    from collections import Counter

    from sklearn.model_selection import StratifiedGroupKFold

    multi = any(isinstance(y, (list, tuple, set)) for y in labels)
    if multi:
        freq = Counter(c for y in labels for c in y)
        key = [min(y, key=lambda c: (freq[c], str(c))) if y else "_none" for y in labels]
    else:
        key = list(labels)
    count = Counter(key)
    key = np.array([str(k) if count[k] >= n_splits else "_rare" for k in key])
    g = np.arange(len(labels)) if groups is None else np.asarray(groups)
    out = np.empty((len(labels), n_repeats), dtype=int)
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        with warnings.catch_warnings():       # a pooled rare stratum may still be small
            warnings.simplefilter("ignore", UserWarning)
            for s, (_, ho) in enumerate(cv.split(np.zeros(len(labels)), key, g)):
                out[ho, r] = s
    return out
