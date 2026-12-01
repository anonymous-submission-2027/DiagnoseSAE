"""Decide: does the concept set the answer?

concept_swap   replace each held-out item's component in the concept subspace C by a
               donor's from another class, against a control donor of the same class
               matched on the size of the change. Reports the change in the donor
               class's log-odds (swap minus control) and the share of answers that move
               into the donor's class (swap vs control).
calibration    balanced accuracy of the model's answer, raw, with fitted per-label
               offsets, and after subtracting a label-free prior. The gain from fitting is
               read against a null (fit_gain_null): offsets fitted on shuffled training
               labels still raise balanced accuracy when the raw answer is dominated by one
               label, so "the decision rule is biased" needs a gain whose paired bootstrap
               interval excludes 0 and that also exceeds the null's 99th percentile.
               The paper's protocol is cross-fitted on folds: held_out, fold_gain_null.

The swap's effect on the scores is exact at the model's last block (readout.py), so all
of this runs on stored activations. See the paper (Section 3) and docs/apply_to_your_task.md (Implementation notes).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..concept import BORROW_LAMBDA, basis, borrowed_contrasts, class_stats, contrasts
from ..stats import boot_ci, perm_pvalue, pvalue_interval, set_lo


def concept_swap(A: np.ndarray, gold: list[list[int]], assign: np.ndarray, multi: bool,
                 readout: Callable[[np.ndarray, int], np.ndarray], rng: np.random.Generator,
                 n_donors: int = 5, repeat: int = 0, n_splits: int = 4,
                 A_fit: np.ndarray | None = None, groups: np.ndarray | None = None,
                 answer: Callable[[np.ndarray, int], np.ndarray] | None = None,
                 min_overlap_fallback: bool = True, control_needs_overlap: bool = False,
                 unit: str = "pair", fit_dtype=np.float32, Cs: list | None = None,
                 strata: np.ndarray | None = None) -> dict:
    """The concept swap on held-out items.

    A        (n, D) activations the readout is applied to
    gold     gold class indices per item (one-element lists for single-label tasks)
    readout  readout(X, i) -> restricted log-odds (rows of X) for item i; `i` lets the
             readout use item-specific constants (e.g. continuation scores for spans)
    answer   answer(X, i) -> the model's answer class per row; default: argmax of readout
    A_fit    activations C is fitted on (default A); e.g. with a confound regressed out
    groups   donors must come from another group (e.g. another article for spans)
    min_overlap_fallback   multi-label: if no item shares no class with i, use the items
             with the least overlap as swap donors
    control_needs_overlap  multi-label: skip items whose best control shares no class
    unit     'pair': statistics over (item, donor) pairs; 'item': per item first (mean
             over its donors), then over items. The default stays 'pair' because the paper's
             stored per-language cells were made with it (experiments/17); diagnose() and
             docs/apply_to_your_task.md (Implementation notes) resample documents ('item')
    strata   with unit='item': the items are resampled within these strata (one value per item,
             e.g. language; stats.strat_boot), so the stratum mix is held fixed. None: one
             stratum, the ordinary bootstrap over items (identical to boot_ci)
    Cs       C per split of `repeat`, fitted elsewhere (e.g. borrowed_bases); None skips a split
    """
    A_fit = A if A_fit is None else A_fit
    n = len(A)
    grp = np.arange(n) if groups is None else np.asarray(groups)
    classes_of = [set(g) for g in gold]
    clean = np.concatenate([readout(A[i][None], i) for i in range(n)])
    clean_ans = (np.array([answer(A[i][None], i)[0] for i in range(n)]) if answer
                 else clean.argmax(1))
    spec, into_d, into_s, ratio, owner, ranks = [], [], [], [], [], []
    for s in range(n_splits):
        tr = assign[:, repeat] != s
        held = np.where(~tr)[0]
        if Cs is None:
            labs = [gold[i] for i in np.where(tr)[0]]
            D = contrasts(A_fit[tr].astype(fit_dtype), labs if multi else [g[0] for g in labs], multi)
            C = None if D is None or len(D) < 2 else basis(D).astype(np.float64)
        else:
            C = Cs[s]
        if C is None:
            continue
        ranks.append(C.shape[1])
        AC = A @ C
        for i in held:
            gi = classes_of[i]
            other = np.array([j for j in range(n) if j != i and grp[j] != grp[i]])
            if multi:
                diff = [j for j in other if not (gi & classes_of[j])]
                if not diff and min_overlap_fallback and len(other):
                    ov = np.array([len(gi & classes_of[j]) for j in other])
                    diff = list(other[ov == ov.min()])
                jac = np.array([len(gi & classes_of[j]) / len(gi | classes_of[j]) for j in other])
                if not len(other) or (control_needs_overlap and jac.max() == 0):
                    continue
                same = other[jac == jac.max()]
            else:
                diff = [j for j in other if gold[j][0] != gold[i][0]]
                same = np.array([j for j in other if gold[j][0] == gold[i][0]])
            if not len(diff) or not len(same):
                continue
            ns = np.linalg.norm(AC[i] - AC[same], axis=1)
            for jd in rng.choice(diff, size=min(n_donors, len(diff)), replace=False):
                jd = int(jd)
                dd = C @ (C.T @ (A[i] - A[jd]))
                js = int(same[np.argmin(np.abs(ns - np.linalg.norm(dd)))])
                ds = C @ (C.T @ (A[i] - A[js]))
                X = np.stack([A[i] - dd, A[i] - ds])
                lo = readout(X, i)
                Gd = gold[jd]
                base = set_lo(clean[i], Gd)[0]
                sl = set_lo(lo, Gd)
                spec.append((sl[0] - base) - (sl[1] - base))
                ans = answer(X, i) if answer else lo.argmax(1)
                was = clean_ans[i] in Gd
                into_d.append(int(not was and ans[0] in Gd))
                into_s.append(int(not was and ans[1] in Gd))
                ratio.append(float(np.linalg.norm(ds) / max(np.linalg.norm(dd), 1e-12)))
                owner.append(i)
    spec, owner = np.array(spec), np.array(owner)
    if unit == "item":
        items = np.unique(owner)
        per = np.array([spec[owner == u].mean() for u in items])
        if strata is None:
            effect, ci = float(per.mean()), boot_ci(per)
        else:
            from ..stats import strat_boot
            effect, ci = strat_boot(per, strata=np.asarray(strata)[items])
    else:
        effect, ci = float(spec.mean()), boot_ci(spec)
    # per-pair values, so the effect can be bootstrapped over items (or documents / articles
    # via `item`) within strata such as language: stats.strat_boot(pairs["specific"],
    # units=<document of pairs["item"]>, strata=<language of pairs["item"]>)
    pairs = {"item": owner, "specific": spec, "into_swap": np.array(into_d, dtype=np.int8),
             "into_control": np.array(into_s, dtype=np.int8)}
    return {"n_items": n, "n_pairs": int(len(spec)), "items_tested": int(len(np.unique(owner))),
            "ranks": ranks, "specific": effect, "specific_ci": ci, "ci_unit": unit,
            "into_donor_swap": float(np.mean(into_d)), "into_donor_control": float(np.mean(into_s)),
            "size_ratio_median": float(np.median(ratio)), "clean_answer": clean_ans, "pairs": pairs}


def borrowed_bases(data: dict, target, multi: bool, keep=None, lam: float = BORROW_LAMBDA, repeat: int = 0,
                   n_splits: int = 4, dtype=np.float32) -> list:
    """C per split of `repeat` for one group, its class contrasts partially pooled with the other groups'
    (concept.borrowed_contrasts). `data`: perceive.group_data(...). None where fewer than two rows."""
    out = []
    for s in range(n_splits):
        f = repeat * n_splits + s
        stats = {g: class_stats(d["A"][d["tr"][f]].astype(dtype), d["Y"][d["tr"][f]], multi) for g, d in data.items()}
        rows, _ = borrowed_contrasts(stats, target, multi, keep, lam)
        out.append(None if len(rows) < 2 else basis(rows).astype(np.float64))
    return out


def projection_auc(A: np.ndarray, Y: np.ndarray, assign: np.ndarray, Cs: list, score: Callable,
                   repeat: int = 0) -> tuple[float, float]:
    """Mean one-vs-rest output AUC on held-out items, clean and with C projected out
    (a - P_C(a - mean of the training items)): descriptive, how much of the ranking C carries.
    Y (n, K) 0/1, score(X) -> (rows, K) scores."""
    from ..stats import auc
    Yh, Sc, Sp = [], [], []
    for s, C in enumerate(Cs):
        if C is None:
            continue
        tr = assign[:, repeat] != s
        Ah = A[~tr]
        Yh.append(Y[~tr]); Sc.append(score(Ah)); Sp.append(score(Ah - ((Ah - A[tr].mean(0)) @ C) @ C.T))
    Yh = np.vstack(Yh)
    mauc = lambda S: float(np.mean([a for a in (auc(Yh[:, k], S[:, k]) for k in range(Yh.shape[1])) if a is not None]))
    return mauc(np.vstack(Sc)), mauc(np.vstack(Sp))


# ----------------------------------------------------------------------------- calibration

def balanced_accuracy(y, pred, K: int | None = None) -> float:
    """Mean per-class recall. `y` is a class index per item, or a boolean (n, K) gold
    matrix for multi-label items (a class's recall is then the share of items carrying
    it whose prediction is that class)."""
    y = np.asarray(y); pred = np.asarray(pred)
    if y.ndim == 2:
        return float(np.mean([np.mean(pred[y[:, k]] == k) for k in range(y.shape[1]) if y[:, k].any()]))
    K = K or int(max(y.max(), pred.max()) + 1)
    return float(np.mean([np.mean(pred[y == k] == k) for k in range(K) if (y == k).any()]))


def fit_offsets_coordinate(S, y, K, passes: int = 6, n_grid: int = 161) -> np.ndarray:
    """Additive per-class offsets (class 0 fixed at 0) maximising balanced accuracy by
    coordinate ascent with a shrinking search window. Recommended for new tasks."""
    o = np.zeros(K); best = balanced_accuracy(y, S.argmax(1), K)
    span = float(np.percentile(np.abs(S - S.mean(1, keepdims=True)), 99)) + 1
    for _ in range(passes):
        improved = False
        for c in range(1, K):
            for v in np.linspace(o[c] - span, o[c] + span, n_grid):
                oo = o.copy(); oo[c] = v
                b = balanced_accuracy(y, (S + oo).argmax(1), K)
                if b > best + 1e-12:
                    best, o, improved = b, oo, True
        span /= 4
        if not improved and span < 1e-3:
            break
    return o


def fit_offsets_grid2d(S, y) -> np.ndarray:
    """Three classes: the two free offsets (class 0 fixed at 0) on a coarse grid, then a
    fine grid around the best point."""
    span = np.percentile(np.abs(S - S[:, :1]), 99) + 1
    best = (-1.0, np.zeros(3))
    for step, centre, width in [(span / 40, (0, 0), span), (span / 400, None, span / 20)]:
        c = best[1][1:] if centre is None else np.array(centre)
        g1 = np.arange(c[0] - width, c[0] + width + 1e-9, step)
        g2 = np.arange(c[1] - width, c[1] + width + 1e-9, step)
        for o1 in g1:
            for o2 in g2:
                o = np.array([0.0, o1, o2]); v = balanced_accuracy(y, (S + o).argmax(1), 3)
                if v > best[0]:
                    best = (v, o)
    return best[1]


def fit_offsets_coordinate_fixed(S, y, K, lo: float, hi: float, steps: int, rounds: int,
                                 fix_first: bool = True, eps: float = 0.0,
                                 subtract: bool = False) -> np.ndarray:
    """Coordinate ascent over a fixed grid [lo, hi] (`steps` values, `rounds` sweeps);
    class 0 fixed at 0 if `fix_first`. A value replaces the current one only if it
    improves balanced accuracy by more than `eps`. With `subtract`, the offsets are
    subtracted from the scores (S - o) instead of added; apply them the same way."""
    o = np.zeros(K); sg = -1.0 if subtract else 1.0
    for _ in range(rounds):
        for k in (range(1, K) if fix_first else range(K)):
            best, bo = balanced_accuracy(y, (S + sg * o).argmax(1), K), o[k]
            for v in np.linspace(lo, hi, steps):
                o[k] = v
                b = balanced_accuracy(y, (S + sg * o).argmax(1), K)
                if b > best + eps:
                    best, bo = b, v
            o[k] = bo
    return o


def bootstrap_bacc(y, pred, K, rng: np.random.Generator, n: int = 1000) -> list[float]:
    """95% percentile bootstrap interval of balanced accuracy over items."""
    y, pred = np.asarray(y), np.asarray(pred); m = len(y)
    v = [balanced_accuracy(y[i], pred[i], K) for i in (rng.integers(0, m, m) for _ in range(n))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def calibrate(S_train, y_train, S_eval, y_eval, K: int, prior=None, fit=None,
              groups_train=None, groups_eval=None) -> dict:
    """Balanced accuracy on the evaluation items: raw argmax; after subtracting a
    label-free prior (`prior`, one score per class, e.g. the scores with the document
    removed); with offsets fitted on the training items (pooled, and per group if
    groups are given). `fit(S, y) -> offsets` defaults to fit_offsets_coordinate."""
    fit = fit or (lambda S, y: fit_offsets_coordinate(S, y, K))
    o = fit(S_train, y_train)
    preds = {"raw": S_eval.argmax(1), "fitted_pooled": (S_eval + o).argmax(1)}
    if prior is not None:
        preds["pmi"] = (S_eval - np.asarray(prior)).argmax(1)
    if groups_train is not None:
        gt, ge = np.asarray(groups_train), np.asarray(groups_eval)
        p = np.empty(len(S_eval), int)
        for g in sorted(set(ge.tolist())):
            og = fit(S_train[gt == g], y_train[gt == g])
            p[ge == g] = (S_eval[ge == g] + og).argmax(1)
        preds["fitted_per_group"] = p
    out = {k: {"bacc": balanced_accuracy(y_eval, p, K), "acc": float(np.mean(p == np.asarray(y_eval))),
               "modal_share": float(np.bincount(p, minlength=K).max() / len(p))} for k, p in preds.items()}
    out["offsets_pooled"] = np.asarray(o).tolist()
    out["_preds"] = preds
    return out


def bootstrap_gain(y, pred_raw, pred_fit, K, n: int = 1000, seed: int = 0) -> list[float]:
    """95% paired bootstrap interval of balanced accuracy (fitted minus raw) over items.
    Its own seeded stream, so it never moves another null's draws."""
    y, pr, pf = np.asarray(y), np.asarray(pred_raw), np.asarray(pred_fit)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(balanced_accuracy(y[i], pf[i], K) - balanced_accuracy(y[i], pr[i], K))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def fit_gain_null(S_train, y_train, S_eval, y_eval, K: int, rng: np.random.Generator,
                  n_perm: int = 500, fit=None, groups_train=None) -> dict:
    """The gain from fitting offsets (fitted minus raw balanced accuracy on the evaluation
    items), read against a permutation null: the whole fit repeated with the TRAINING
    labels shuffled (within `groups_train`, if given), the evaluation labels untouched.

    Fitting a few free numbers on one split and scoring on another is not free: when the
    raw answer is dominated by one label, any offset that breaks the dominance raises
    balanced accuracy, whatever the labels. The null measures what fitting buys for
    nothing. A decision rule counts as biased only if the gain's paired bootstrap interval
    excludes 0 AND the gain is above the null's 99th percentile. Either alone misleads: a
    percentile far above 99 with a nil gain (a good raw answer that shuffled fits damage),
    or a clear gain that shuffled labels buy just as well (a one-label default)."""
    fit = fit or (lambda S, y: fit_offsets_coordinate(S, y, K))
    y_train, y_eval = np.asarray(y_train), np.asarray(y_eval)
    raw = S_eval.argmax(1)
    fitted = (S_eval + fit(S_train, y_train)).argmax(1)
    base = balanced_accuracy(y_eval, raw, K)
    observed = balanced_accuracy(y_eval, fitted, K) - base
    ci = bootstrap_gain(y_eval, raw, fitted, K)
    g = np.zeros(len(y_train), int) if groups_train is None else np.asarray(groups_train)
    null = []
    for _ in range(n_perm):
        yp = y_train.copy()
        for grp in sorted(set(g.tolist())):
            idx = np.where(g == grp)[0]
            yp[idx] = y_train[rng.permutation(idx)]
        null.append(balanced_accuracy(y_eval, (S_eval + fit(S_train, yp)).argmax(1), K) - base)
    null = np.array(null)
    pct = float(100 * (null < observed).mean())
    return {"observed": float(observed), "n_perm": n_perm, "null_median": float(np.median(null)),
            "null_p99": float(np.quantile(null, 0.99)), "pctile": pct,
            "p_value": perm_pvalue(observed, null), "gain_ci": ci, "biased": bool(ci[0] > 0 and pct > 99)}


def fit_threshold(m, y) -> float:
    """The cut on a binary margin m (answer yes if m > cut) maximising balanced accuracy: a midpoint
    between neighbouring distinct margins, or just outside them."""
    c = np.unique(m)
    c = np.concatenate([[c[0] - 1], (c[:-1] + c[1:]) / 2, [c[-1] + 1]])
    return float(c[int(np.argmax([balanced_accuracy(y, (m > t).astype(int), 2) for t in c]))])


def predict_offsets(S, o) -> np.ndarray:
    return (S if o is None else S + o).argmax(1)


def predict_threshold(m, t) -> np.ndarray:
    return (m > (0 if t is None else t)).astype(int)


def held_out(S, y, fold, fit, predict, groups=None, min_train: int = 0) -> np.ndarray:
    """One prediction per item, from the fit on the training part of the split holding it out
    (`fold`: the split of each item in one assignment). With `groups`, one fit per group (e.g.
    language); a group with at most `min_train` training items keeps the raw answer."""
    y, fold = np.asarray(y), np.asarray(fold)
    pred = np.empty(len(y), int)
    for sv in sorted(set(fold.tolist())):
        tr, ho = fold != sv, fold == sv
        for g in [None] if groups is None else sorted(set(np.asarray(groups).tolist())):
            a, b = (tr, ho) if g is None else (tr & (groups == g), ho & (groups == g))
            if b.any():
                pred[b] = predict(S[b], fit(S[a], y[a]) if a.sum() > min_train else None)
    return pred


def strat_boot_bacc(y, p, K: int, strata, ref=None, n: int = 1000, seed: int = 0) -> list[float]:
    """95% bootstrap interval of balanced accuracy, items resampled within each stratum (language), so
    the mix is held fixed; with `ref` (another prediction for the same items) the paired difference
    bacc(p) - bacc(ref). Its own seeded stream."""
    y, p, strata = np.asarray(y), np.asarray(p), np.asarray(strata)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in sorted(set(strata.tolist()))]
    v = []
    for _ in range(n):
        i = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        b = balanced_accuracy(y[i], p[i], K)
        v.append(b - balanced_accuracy(y[i], np.asarray(ref)[i], K) if ref is not None else b)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def fold_gain_null(S, y, fold, groups, K: int, rng: np.random.Generator, n_perm: int = 500,
                   fit=None, predict=predict_offsets, return_null: bool = False) -> dict:
    """fit_gain_null under the fold protocol: the gain of `held_out` predictions (one assignment) over
    raw, against the same cross-fit with each training part's labels permuted within `groups`; the
    held-out labels are never permuted. Draws in a fixed order (split, then group), so a seeded
    `rng` reproduces them."""
    fit = fit or (lambda S_, y_: fit_offsets_coordinate(S_, y_, K))
    y, fold, groups = np.asarray(y), np.asarray(fold), np.asarray(groups)
    base = balanced_accuracy(y, predict(S, None), K)

    def gain(r):
        pred = np.empty(len(y), int)
        for sv in sorted(set(fold.tolist())):
            tr, ho = fold != sv, fold == sv
            ytr = y[tr].copy()
            if r is not None:
                g = groups[tr]
                for L in sorted(set(g.tolist())):
                    i = np.flatnonzero(g == L)
                    ytr[i] = ytr[r.permutation(i)]
            pred[ho] = predict(S[ho], fit(S[tr], ytr))
        return balanced_accuracy(y, pred, K) - base

    obs = gain(None)
    null = np.array([gain(rng) for _ in range(n_perm)])
    out = {"observed": float(obs), "n_perm": n_perm, "null_median": float(np.median(null)),
           "null_p99": float(np.quantile(null, 0.99)), "pctile": float(100 * (null < obs).mean()),
           "p_value": perm_pvalue(obs, null), "interval": pvalue_interval(null, obs)}
    return (out, null) if return_null else out
