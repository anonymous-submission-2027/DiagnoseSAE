"""Perceive: is the distinction present in the activations?

The concept subspace C is fitted on the training part of every fold; its stability is
the mean affinity between the fits, compared with the same statistic after permuting
the labels within each group (for example within language). See the paper (Section 3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..concept import BORROW_LAMBDA, basis, borrowed_contrasts, class_stats, contrasts, indicator
from ..folds import iter_folds


@dataclass
class FoldFit:
    """C fitted on one fold's training part, and the held-out documents' coordinates in
    C (centred by the training mean)."""
    C: np.ndarray            # (D, r) orthonormal basis
    coords: np.ndarray       # (n_heldout, r)
    energy: float            # ||P_C A||_F^2 on the held-out part


def fit_folds(A: np.ndarray, labels: list, assign: np.ndarray, multi: bool,
              n_splits: int = 4) -> list[FoldFit]:
    """Fit C on every fold. Folds whose training part yields fewer than two contrasts
    are skipped."""
    fits = []
    for tr, ho in iter_folds(assign, n_splits):
        D = contrasts(A[tr], [l for l, t in zip(labels, tr) if t], multi)
        if D is None or len(D) < 2:
            continue
        C = basis(D)
        P = (A[ho] - A[tr].mean(0)) @ C
        fits.append(FoldFit(C, P, float((P ** 2).sum())))
    return fits


def group_data(A_by: dict, labels_by: dict, assign_by: dict, classes: list, multi: bool,
               n_splits: int = 4) -> dict:
    """What the partially pooled fit needs, per group (language): its activations (prepared as
    the group's own scope prepares them), class indicators over one common class list, and the
    training mask of every fold."""
    return {g: dict(A=A_by[g], Y=indicator(labels_by[g], classes, multi),
                    tr=[tr for tr, _ in iter_folds(assign_by[g], n_splits)]) for g in A_by}


def fit_folds_borrowed(data: dict, target, multi: bool, keep=None, lam: float = BORROW_LAMBDA,
                       Ys: dict | None = None):
    """fit_folds for one group with class contrasts partially pooled across groups
    (concept.borrowed_contrasts). Returns the fits and, per fit, (fold, contrast rows, class
    indices) for the concept AUC. `Ys`: replacement indicators per group (a permutation draw)."""
    A, trs = data[target]["A"], data[target]["tr"]
    fits, dirs = [], []
    for f, tr in enumerate(trs):
        stats = {g: class_stats(d["A"][d["tr"][f]], (d["Y"] if Ys is None else Ys[g])[d["tr"][f]], multi)
                 for g, d in data.items()}
        rows, idx = borrowed_contrasts(stats, target, multi, keep, lam)
        if len(rows) < 2:
            continue
        C = basis(rows)
        P = (A[~tr] - A[tr].mean(0)) @ C
        fits.append(FoldFit(C, P, float((P ** 2).sum())))
        dirs.append((f, rows, idx))
    return fits, dirs


def concept_auc_rows(A: np.ndarray, Y: np.ndarray, trs: list, dirs: list, classes: list) -> dict:
    """Concept AUC on given per-fold class directions (the partially pooled ones): held-out
    one-vs-rest AUC of the projection onto each class's direction, all held-out pairs."""
    from ..stats import auc
    per = {c: [] for c in classes}
    for f, rows, idx in dirs:
        tr = trs[f]
        Aho = A[~tr] - A[tr].mean(0)
        for row, c in zip(rows, idx):
            yk, n = Y[~tr, c].astype(int), float(np.linalg.norm(row))
            if 0 < yk.sum() < len(yk) and n > 0:
                per[classes[c]].append(float(auc(yk, Aho @ (row / n))))
    out = {c: float(np.mean(v)) for c, v in per.items() if v}
    return {"per_class": out, "mean": float(np.mean(list(out.values()))) if out else None,
            "n_folds": {c: len(v) for c, v in per.items()}, "within_groups": False}


def fold_directions(A: np.ndarray, y, assign: np.ndarray, n_splits: int = 4) -> np.ndarray:
    """C for one question per label: per fold, the unit contrast on the training part (mean of the
    documents with the label minus mean of the rest). (F, d)."""
    y = np.asarray(y, dtype=float); out = []
    for tr, _ in iter_folds(assign, n_splits):
        d = y[tr] @ A[tr] / y[tr].sum() - (1 - y[tr]) @ A[tr] / (1 - y[tr]).sum()
        out.append(d / np.linalg.norm(d))
    return np.stack(out)


def fold_directions_borrowed(data: dict, target, lam: float = BORROW_LAMBDA, Ys: dict | None = None):
    """fold_directions for one group, the contrast partially pooled across groups. `data`:
    group_data(...) over one class (the question's label). None if a fold has no direction."""
    out = []
    for f in range(len(data[target]["tr"])):
        stats = {g: class_stats(d["A"][d["tr"][f]], (d["Y"] if Ys is None else Ys[g])[d["tr"][f]], True)
                 for g, d in data.items()}
        rows, _ = borrowed_contrasts(stats, target, True, None, lam)
        if not len(rows):
            return None
        out.append(rows[0] / np.linalg.norm(rows[0]))
    return np.stack(out)


def direction_auc(A: np.ndarray, y, trs: list, dirs: np.ndarray, groups=None) -> float | None:
    """Concept AUC of a one-direction concept: per fold, the held-out AUC of the projection onto
    that fold's direction (within groups and pair-weighted when given); mean over folds."""
    from ..stats import auc, strat_auc
    y = np.asarray(y); v = []
    for tr, c in zip(trs, dirs):
        ho = ~tr
        if not 0 < y[ho].sum() < ho.sum():
            continue
        s = (A[ho] - A[tr].mean(0)) @ c
        a = auc(y[ho], s) if groups is None else strat_auc(y[ho], s, np.asarray(groups)[ho])[0]
        if a is not None:
            v.append(a)
    return float(np.mean(v)) if v else None


def share_in_class_span(A: np.ndarray, y, cls, classes: list, min_n: int = 20) -> float:
    """Share of the unit contrast of y (mean of y = 1 minus mean of y = 0) lying in the span of the
    positives' class contrasts (class mean minus the positives' mean; classes with at least `min_n`
    positives). E.g. how much of the presence direction is persuasion type."""
    y, cls = np.asarray(y), np.asarray(cls, dtype=object)
    Ap, cp = A[y == 1], cls[y == 1]
    T = basis(np.stack([Ap[cp == c].mean(0) - Ap.mean(0) for c in classes if (cp == c).sum() >= min_n]))
    d = A[y == 1].mean(0) - A[y == 0].mean(0)
    return float(((T.T @ (d / np.linalg.norm(d))) ** 2).sum())


def affinity(Cs: list[np.ndarray]) -> float:
    """Mean over all pairs of fits of aff(C_i, C_j) = ||C_i^T C_j||_F^2 / min rank."""
    return float(np.mean([
        (np.linalg.svd(Cs[i].T @ Cs[j], compute_uv=False) ** 2).sum()
        / min(Cs[i].shape[1], Cs[j].shape[1])
        for i in range(len(Cs)) for j in range(i + 1, len(Cs))]))


def permute_within(labels: list, groups: np.ndarray, rng: np.random.Generator) -> list:
    """The labels shuffled among documents of the same group (a within-group null)."""
    out = list(labels)
    for g in sorted(set(np.asarray(groups).tolist())):
        idx = np.where(np.asarray(groups) == g)[0]
        for x, y in zip(idx, rng.permutation(idx)):
            out[x] = labels[y]
    return out


def concept_auc(A: np.ndarray, labels: list, assign: np.ndarray, multi: bool,
                classes: list | None = None, groups: np.ndarray | None = None,
                n_splits: int = 4, min_side: int = 5) -> dict:
    """Held-out one-vs-rest AUC of the projection onto each class's training contrast.

    The perceive rung's counterpart to a probe AUC and the output AUC: the direction C is
    built from, used as a classifier with no weights of its own. A probe fits weights, so
    it can only do better; the model's own scores fit nothing. The score of a held-out
    document is (a_d - mean of the training part) . (class contrast), cross-fitted over the
    same folds as C. The contrast follows `concept.contrasts`: class mean minus the mean of
    the class means (single-label), or mean with the label minus mean without it
    (multi-label, at least `min_side` documents on each side).

    With `groups` (for example language) each fold's AUC is taken within groups and
    pair-weighted (stats.strat_auc), so the group mix cannot do part of the ranking. The
    per-class value is the mean over folds; `mean` is the mean over classes."""
    from ..stats import strat_auc
    classes = classes or sorted({c for l in labels for c in (l if multi else [l])})
    grp = np.zeros(len(A), int) if groups is None else np.asarray(groups)
    per = {c: [] for c in classes}
    for tr, ho in iter_folds(assign, n_splits):
        Atr, Aho = A[tr], A[ho] - A[tr].mean(0)
        ytr = [l for l, t in zip(labels, tr) if t]
        yho = [l for l, t in zip(labels, ho) if t]
        if not multi:
            mus = {c: Atr[np.array([l == c for l in ytr])].mean(0) for c in classes if any(l == c for l in ytr)}
            grand = np.mean(list(mus.values()), 0)
        for c in classes:
            mtr = np.array([(c in l) if multi else (l == c) for l in ytr])
            yk = np.array([(c in l) if multi else (l == c) for l in yho], int)
            if not 0 < yk.sum() < len(yk):
                continue
            if multi:
                if mtr.sum() < min_side or (~mtr).sum() < min_side:
                    continue
                d = Atr[mtr].mean(0) - Atr[~mtr].mean(0)
            else:
                if c not in mus:
                    continue
                d = mus[c] - grand
            nd = float(np.linalg.norm(d))
            if nd == 0:
                continue
            v, _ = strat_auc(yk, Aho @ (d / nd), grp[ho])
            if v is not None:
                per[c].append(v)
    out = {c: float(np.mean(v)) for c, v in per.items() if v}
    return {"per_class": out, "mean": float(np.mean(list(out.values()))) if out else None,
            "n_folds": {c: len(v) for c, v in per.items()}, "within_groups": groups is not None}
