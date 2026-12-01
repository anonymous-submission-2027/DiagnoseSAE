"""Statistics shared by the causal and concept-level analyses."""
from __future__ import annotations

import numpy as np


def set_lo(Lo, G) -> np.ndarray:
    """Log-odds that the answer is in the class set G, exact in log space.

    Lo: per-class restricted log-odds, (K,) or (n, K). They satisfy p_k = sigmoid(l_k)
    with p the softmax over the classes, so log p_k = -log(1 + exp(-l_k)) and
        l_G = logsumexp_{k in G} log p_k - logsumexp_{k not in G} log p_k.
    With |G| = 1 this is l_k exactly. Returns (n,). Computed in log space, so it stays
    exact for large margins, where summing probabilities would saturate."""
    Lo = np.atleast_2d(np.asarray(Lo, dtype=float))
    logp = -np.logaddexp(0.0, -Lo)
    G = sorted(set(G)); notG = [k for k in range(Lo.shape[1]) if k not in G]
    lse = lambda X: np.logaddexp.reduce(X, axis=1)
    return lse(logp[:, G]) - lse(logp[:, notG])


def set_lo_scores(S, G) -> np.ndarray:
    """Log-odds of the class set G from per-class log-scores S (K,) or (n, K) whose
    softmax is the class distribution: LSE_{k in G} S_k - LSE_{k not in G} S_k."""
    S = np.atleast_2d(np.asarray(S, dtype=float))
    G = sorted(set(G)); notG = [k for k in range(S.shape[1]) if k not in G]
    return np.logaddexp.reduce(S[:, G], axis=1) - np.logaddexp.reduce(S[:, notG], axis=1)


def boot_ci(x, n: int = 2000, seed: int = 0) -> list[float]:
    """95% percentile bootstrap interval of the mean."""
    x = np.asarray(x, dtype=float); rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def auc(y, s):
    """ROC AUC, or None when y has one class only."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def strat_auc(y, score, strata):
    """AUC over same-stratum (positive, negative) pairs only, weighted by pair count.

    Pooling groups (for example languages) lets the group mix do part of the ranking: a
    positive in one group is compared with a negative in another, and where the groups
    differ in score level or in prevalence those pairs order by group rather than by the
    distinction being measured. Restricting the comparison to pairs inside one stratum and
    weighting each stratum by its number of such pairs gives the share of correctly ordered
    within-stratum pairs over the whole set; with one stratum it is the ordinary AUC.

    Returns (value, {stratum: AUC}); the value is None when no stratum has both classes."""
    from sklearn.metrics import roc_auc_score
    y, score, strata = np.asarray(y), np.asarray(score), np.asarray(strata)
    num = den = 0.0
    per = {}
    for g in np.unique(strata):
        m = strata == g
        npos, nneg = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        if npos == 0 or nneg == 0:
            continue
        a = float(roc_auc_score(y[m], score[m]))
        per[str(g)] = a
        num += npos * nneg * a
        den += npos * nneg
    return (num / den if den else None), per


def fold_stability(dirs) -> float | None:
    """Stability of a rank-one concept: the mean squared cosine between the fold directions.

    `dirs` is (F, d), one direction per fold (for example one class contrast per label, as
    a yes/no question per label gives). With one direction per fold there is one principal
    angle per pair, so this equals the fold affinity of the subspace case. Returns None
    with fewer than two folds."""
    U = np.asarray(dirs, dtype=float)
    if U.ndim != 2 or U.shape[0] < 2:
        return None
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    G = U @ U.T
    iu = np.triu_indices(len(U), k=1)
    return float(np.mean(G[iu] ** 2))


def strat_boot(values, units=None, strata=None, n: int = 2000, seed: int = 0) -> tuple[float, list[float]]:
    """Mean of `values` with a 95% percentile bootstrap interval that resamples `units`
    (for example documents, when several values come from one document) within `strata`
    (for example languages), so the stratum mix is held fixed. With one stratum and one
    value per unit it is the ordinary bootstrap of the mean, which is what a single-corpus
    study would run. Returns (mean, [lo, hi])."""
    v = np.asarray(values, dtype=float)
    u = np.arange(len(v)) if units is None else np.asarray(units)
    s = np.zeros(len(v), int) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    groups = []                                   # per stratum: the value indices of each unit
    for g in np.unique(s):
        m = np.where(s == g)[0]
        uu = u[m]
        groups.append([m[uu == x] for x in np.unique(uu)])
    draws = np.empty(n)
    for b in range(n):
        idx = np.concatenate([np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))]) for g in groups])
        draws[b] = v[idx].mean()
    return float(v.mean()), [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def perm_pvalue(observed: float, null) -> float:
    """One-sided permutation p-value, (1 + #{null >= observed}) / (1 + n): ties count
    against the observed value."""
    null = np.asarray(null, dtype=float)
    return float((1 + (null >= observed).sum()) / (1 + len(null)))


def pvalue_interval(null, observed: float, level: float = 0.95) -> dict:
    """What a finite number of null draws says about a one-sided p-value.

    percentile  share of draws below the observed value, in percent (the reported figure)
    p_value     (1 + #{null >= observed}) / (1 + n)
    interval    Clopper-Pearson interval of the exceedance probability at `level`
    reading     against the 99 bar: "pass" if the whole interval is below 0.01, "fail" if it is
                above, "undecided" if it contains 0.01. A cell near the bar stays undecided at any
                practical number of draws; report it as such instead of redrawing."""
    from scipy.stats import beta
    null = np.asarray(null, dtype=float); n = len(null); k = int((null >= observed).sum()); a = (1 - level) / 2
    lo = float(beta.ppf(a, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0
    return {"percentile": float(100 * (null < observed).mean()), "p_value": (1 + k) / (1 + n), "n": n,
            "interval": [lo, hi], "reading": "pass" if hi < 0.01 else ("fail" if lo > 0.01 else "undecided")}
