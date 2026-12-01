"""Deliver: does the distinction reach the directions the label tokens are scored from?

  Q      readout subspace. The paper's basis is Q_E: per class, the mean unembedding row of the
         tokens the readout scores for it (readout.label_token_groups: the first tokens of the
         label's spellings), orthonormalised. It uses no gold labels. (`readout_subspace` builds
         the earlier name-based variant, the mean over all tokens of the label name.)
  gate   share of the held-out between-document variation lying in Q, cross-fitted on the folds,
         against a token null.
  tau    share of the class-distinguishing variation (in C) lying in Q, against a token null and a
         permutation null (C refitted on labels permuted within group).

Token null: Q rebuilt from random vocabulary rows. For Q_E the draw is matched to the readout:
random tokens in groups of the classes' sizes, basis of the group means.

`ladder()` runs perceive and deliver for one scope with one generator: gate null, token null,
permutations, in that order. `ladder_yesno()` does the same for one question per label, where C
and Q are single directions (q_E: {Yes, yes} row minus {No, no} row).

Every pass is read against the 99th percentile of its null (stability: permuted-label affinities;
tau: both nulls). The paper draws 2,000 permutations for every cell and does not redraw: at 200
draws a cell near the bar changes verdict between seeds. Even 2,000 draws leave a cell near the
bar unsettled, so the result also carries the interval of the permutation p-value and its reading
(stats.pvalue_interval). See the paper (Section 3) and docs/apply_to_your_task.md (Implementation notes).
"""
from __future__ import annotations

import numpy as np

from ..concept import basis
from ..folds import iter_folds
from ..stats import pvalue_interval
from .perceive import FoldFit, affinity, concept_auc, fit_folds, permute_within


def label_rows(E: np.ndarray, tok, names: list[str]) -> np.ndarray:
    """Mean unembedding row of each name's tokens (tokenised with a leading space and
    underscores as spaces, as the label appears in the prompt)."""
    return np.stack([E[tok(" " + n.replace("_", " "), add_special_tokens=False)["input_ids"]].mean(0)
                     for n in names])


def readout_subspace(E: np.ndarray, tok, labels: list[str], words: dict | None = None) -> np.ndarray:
    """The name-based Q for the given labels. `words` optionally maps a label to several surface
    names whose rows are averaged (for example a persuasion parent to its technique names, when
    the prompt offers the techniques, not the parent's name)."""
    if words is None:
        return basis(label_rows(E, tok, labels))
    return basis(np.stack([label_rows(E, tok, words[l]).mean(0) for l in labels]))


def readout_subspace_E(E: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """Q_E: basis of the readout's class rows, per class the mean unembedding row of its token
    group (readout.label_token_groups, or pooled_token_groups for parents). Classes whose groups
    are identical share a row, so the rank can be below the number of classes."""
    return basis(np.stack([np.asarray(E[list(g)], dtype=np.float64).mean(0) for g in groups]))


def readout_direction_E(E: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """q_E of a two-class readout (a yes/no question, readout.yesno_groups): the unit difference
    of its two class rows."""
    d = np.subtract(*[np.asarray(E[list(g)], dtype=np.float64).mean(0) for g in groups])
    return d / np.linalg.norm(d)


def variance_in(Ac: np.ndarray, Q: np.ndarray) -> float:
    """Mean over documents of the squared length of their component in Q."""
    return float((np.asarray(Ac @ Q) ** 2).sum(1).mean())


def gate_blocks(A: np.ndarray, assign: np.ndarray, n_splits: int = 4) -> list[np.ndarray]:
    """The held-out blocks the gate is read on, each centred on its own training mean, so that
    one cross-fitted definition of the activations serves the whole ladder."""
    return [A[ho] - A[tr].mean(0) for tr, ho in iter_folds(assign, n_splits)]


def share_in(B: np.ndarray, Q: np.ndarray) -> float:
    """Share of the rows' variance that lies in Q: ||B Q||_F^2 / ||B||_F^2 (B centred, Q orthonormal)."""
    return float(((B @ Q) ** 2).sum() / (B ** 2).sum())


def gate(blocks: list[np.ndarray], Q: np.ndarray) -> float:
    """Readout gate G: the mean over folds of the share of the held-out block's variance in Q."""
    return float(np.mean([share_in(B, Q) for B in blocks]))


def transmission(fits: list[FoldFit], Q: np.ndarray) -> list[float]:
    """tau per fold: ||P_Q P_C A||^2 / ||P_C A||^2 on the held-out part."""
    return [float(((f.coords @ (f.C.T @ Q)) ** 2).sum()) / f.energy if f.energy > 0 else np.nan
            for f in fits]


def random_basis(E: np.ndarray, frame_ids: np.ndarray, rank: int, rng: np.random.Generator):
    """A token-null Q: `rank` distinct random vocabulary rows from the frame, orthonormalised."""
    return basis(E[rng.choice(frame_ids, rank, replace=False)])


def grouped_random_basis(E: np.ndarray, frame_ids: np.ndarray, sizes: list[int], rng: np.random.Generator):
    """A token-null draw matched to Q_E: random frame tokens in groups of the classes' sizes,
    basis of the group means."""
    t = rng.choice(frame_ids, int(sum(sizes)), replace=False)
    b = np.cumsum([0] + list(sizes))
    return readout_subspace_E(E, [t[b[c]:b[c + 1]] for c in range(len(sizes))])


def grouped_random_direction(E: np.ndarray, frame_ids: np.ndarray, sizes: list[int], rng: np.random.Generator):
    """A token-null draw matched to q_E: two groups of random frame tokens of the classes' sizes,
    unit difference of their means."""
    t = rng.choice(frame_ids, int(sum(sizes)), replace=False)
    return readout_direction_E(E, [t[:sizes[0]], t[sizes[0]:]])


def _result(n, r, v_obs, gate_null, aff, pa, concept, taus, tn, pn, return_nulls: bool) -> dict:
    tau = float(np.mean(taus)); pn, pa = np.asarray(pn), np.asarray(pa)
    perm = pvalue_interval(pn, tau)
    tok_pct = float(100 * (tn < tau).mean())
    out = dict(
        n=int(n), r_q=int(r),
        gate_v_obs=v_obs, gate_pctile=float(100 * (gate_null < v_obs).mean()),
        fold_affinity=aff, perm_affinity_p95=float(np.quantile(pa, .95)),
        perm_affinity_p99=float(np.quantile(pa, .99)),
        affinity_pctile=float(100 * (pa < aff).mean()),
        perceived=bool(aff > np.quantile(pa, .99)),
        concept_auc=concept["mean"], concept_auc_per_class=concept.get("per_class"),
        tau=tau, tau_sd=float(np.std(taus)),
        token_null_p50=float(np.median(tn)), token_null_p99=float(np.quantile(tn, .99)),
        token_pctile=tok_pct,
        perm_null_p50=float(np.median(pn)), perm_null_p99=float(np.quantile(pn, .99)),
        perm_pctile=perm["percentile"], perm_p_value=perm["p_value"], perm_p_interval=perm["interval"],
        n_perm=int(len(pn)),
        delivered=bool(tok_pct > 99 and perm["percentile"] > 99),
        delivered_interval=("fail" if tok_pct <= 99 else perm["reading"]))
    if return_nulls:
        out["nulls"] = dict(gate=gate_null, token=tn, perm=pn, affinity=pa)
    return out


def ladder(A: np.ndarray, labels: list, assign: np.ndarray, multi: bool, Q: np.ndarray,
           E: np.ndarray, frame_ids: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
           n_gate_null: int = 300, n_token_null: int = 500, n_perm: int = 2000,
           group_sizes: list[int] | None = None, return_nulls: bool = False,
           auc_within_groups: bool = False) -> dict:
    """Perceive and deliver for one scope.

    A            (n, D) activations, already residualised for confounds
    labels       class per document (single-label) or list of classes (multi-label)
    assign       (n, n_repeats) fold assignment
    Q            readout subspace (readout_subspace_E, or readout_subspace)
    E            (vocab, D) unembedding matrix; frame_ids: vocabulary ids the token null
                 draws from (tokens occurring in the corpus)
    groups       group per document for the within-group permutation (e.g. language)
    group_sizes  sizes of the classes' token groups when Q is Q_E: the token null then draws
                 grouped tokens (grouped_random_basis); None: `rank` single tokens
    return_nulls also return the raw null draws under "nulls", so another verdict rule can be
                 read off without a rerun
    auc_within_groups  concept AUC over same-group pairs only. The paper's document and span rows
                 use all pairs (the groups are already regressed out of A); its one-question-per-
                 label rows, where A is not residualised per question, use within-group pairs
    """
    concept = concept_auc(A, labels, assign, multi, groups=groups if auc_within_groups else None)   # no draws
    r = Q.shape[1]
    draw = ((lambda: grouped_random_basis(E, frame_ids, group_sizes, rng)) if group_sizes is not None
            else (lambda: random_basis(E, frame_ids, r, rng)))
    blocks = gate_blocks(A, assign)
    v_obs = gate(blocks, Q)
    gate_null = np.array([gate(blocks, draw()) for _ in range(n_gate_null)])
    fits = fit_folds(A, labels, assign, multi)
    taus = transmission(fits, Q)
    aff = affinity([f.C for f in fits])
    tn = np.array([np.mean(transmission(fits, draw())) for _ in range(n_token_null)])
    pn, pa = [], []
    for _ in range(n_perm):
        pf = fit_folds(A, permute_within(labels, groups, rng), assign, multi)
        pn.append(float(np.mean(transmission(pf, Q))))
        pa.append(affinity([f.C for f in pf]))
    return _result(len(A), r, v_obs, gate_null, aff, pa, concept, taus, tn, pn, return_nulls)


def ladder_borrowed(data: dict, target, labels: list, classes: list, multi: bool, Q: np.ndarray,
                    E: np.ndarray, frame_ids: np.ndarray, rng: np.random.Generator,
                    rng_others: np.random.Generator, lam: float | None = None, n_gate_null: int = 300,
                    n_token_null: int = 500, n_perm: int = 2000, group_sizes: list[int] | None = None,
                    return_nulls: bool = False) -> dict:
    """Perceive and deliver for ONE group (a language) of a multi-group corpus, with the class
    contrasts partially pooled across groups (perceive.fit_folds_borrowed). The paper uses this
    for every per-language cell; the pooled cell uses `ladder`.

    data        perceive.group_data(...) over all groups, each prepared as its own scope
    target      the group read; labels: its documents' labels (data[target] rows, same order)
    classes     the common class list of `data`; classes absent from the target are left out
    rng         the target's stream (gate null, token null, the target's label permutations)
    rng_others  a separate stream for the other groups' label permutations: every group is
                permuted in a null draw, and the target's draws stay those of an unpooled fit
    """
    from ..concept import BORROW_LAMBDA, indicator
    from .perceive import concept_auc_rows, fit_folds_borrowed
    lam = BORROW_LAMBDA if lam is None else lam
    d = data[target]; A = d["A"]
    present = {c for lb in labels for c in (lb if multi else [lb])}
    keep = np.array([c in present for c in classes])
    r = Q.shape[1]
    draw = ((lambda: grouped_random_basis(E, frame_ids, group_sizes, rng)) if group_sizes is not None
            else (lambda: random_basis(E, frame_ids, r, rng)))
    blocks = [A[~tr] - A[tr].mean(0) for tr in d["tr"]]
    v_obs = gate(blocks, Q)
    gate_null = np.array([gate(blocks, draw()) for _ in range(n_gate_null)])
    fits, dirs = fit_folds_borrowed(data, target, multi, keep, lam)
    concept = concept_auc_rows(A, d["Y"], d["tr"], dirs, classes)
    taus = transmission(fits, Q)
    aff = affinity([f.C for f in fits])
    tn = np.array([np.mean(transmission(fits, draw())) for _ in range(n_token_null)])
    idx = np.arange(len(labels)); pn, pa = [], []
    for _ in range(n_perm):
        pl = list(labels)
        for x, y in zip(idx, rng.permutation(idx)):
            pl[x] = labels[y]
        Ys = {g: indicator(pl, classes, multi) if g == target
              else (dg["Y"] if lam == 0 else dg["Y"][rng_others.permutation(len(dg["Y"]))])
              for g, dg in sorted(data.items())}
        pf, _ = fit_folds_borrowed(data, target, multi, keep, lam, Ys)
        pn.append(float(np.mean(transmission(pf, Q))))
        pa.append(affinity([f.C for f in pf]))
    return _result(len(A), r, v_obs, gate_null, aff, pa, concept, taus, tn, pn, return_nulls)


def _direction_cell(blocks, C, q, draw, perms, concept, n, n_gate_null, n_token_null, return_nulls) -> dict:
    """Gate, tau and stability of one direction q against its nulls. `perms` yields the refitted
    directions (F, d) of each permutation draw, or None for a draw without a direction."""
    from ..stats import fold_stability
    v_obs = gate(blocks, q[:, None])
    gate_null = np.array([gate(blocks, draw()[:, None]) for _ in range(n_gate_null)])
    tn = np.array([np.mean((C @ draw()) ** 2) for _ in range(n_token_null)])
    pn, pa = [], []
    for Cp in perms:
        if Cp is not None:
            pn.append(float(np.mean((Cp @ q) ** 2))); pa.append(fold_stability(Cp))
    return _result(n, 1, v_obs, gate_null, fold_stability(C), pa, concept, list((C @ q) ** 2), tn, pn, return_nulls)


def ladder_yesno(A: np.ndarray, y, assign: np.ndarray, q: np.ndarray, E: np.ndarray, frame_ids: np.ndarray,
                 groups: np.ndarray, rng: np.random.Generator, group_sizes: list[int], n_gate_null: int = 300,
                 n_token_null: int = 500, n_perm: int = 2000, return_nulls: bool = False) -> dict:
    """`ladder` for one question per label: A holds the activations under the question about the
    label, y (0/1) its gold, q the readout direction (readout_direction_E). C is one direction per
    fold (perceive.fold_directions), so tau per fold is (c . q)^2 and stability the mean squared
    cosine between folds. Concept AUC within `groups`, pair-weighted. Same draw order as `ladder`."""
    from .perceive import direction_auc, fold_directions
    y = np.asarray(y, dtype=float)
    C = fold_directions(A, y, assign)
    concept = {"mean": direction_auc(A, y, [tr for tr, _ in iter_folds(assign)], C, groups)}
    perms = (fold_directions(A, permute_within(list(y), groups, rng), assign) for _ in range(n_perm))
    draw = lambda: grouped_random_direction(E, frame_ids, group_sizes, rng)
    return _direction_cell(gate_blocks(A, assign), C, q, draw, perms, concept, len(A), n_gate_null, n_token_null,
                           return_nulls)


def ladder_yesno_borrowed(data: dict, target, q: np.ndarray, E: np.ndarray, frame_ids: np.ndarray,
                          rng: np.random.Generator, rng_others: np.random.Generator, group_sizes: list[int],
                          lam: float | None = None, n_gate_null: int = 300, n_token_null: int = 500,
                          n_perm: int = 2000, return_nulls: bool = False) -> dict | None:
    """ladder_yesno for ONE group (a language), the contrast partially pooled across groups as in
    `ladder_borrowed`. `data`: perceive.group_data(...) over the one class the question asks about.
    None if a fold has no direction. A permutation draw without one is dropped (n_perm counts the
    rest)."""
    from ..concept import BORROW_LAMBDA
    from .perceive import direction_auc, fold_directions_borrowed
    lam = BORROW_LAMBDA if lam is None else lam
    d = data[target]; A = d["A"]
    C = fold_directions_borrowed(data, target, lam)
    if C is None:
        return None
    concept = {"mean": direction_auc(A, d["Y"][:, 0], d["tr"], C)}

    def perms():
        for _ in range(n_perm):
            Ys = {g: dg["Y"][rng.permutation(len(dg["Y"]))] if g == target
                  else (dg["Y"] if lam == 0 else dg["Y"][rng_others.permutation(len(dg["Y"]))])
                  for g, dg in sorted(data.items())}
            yield fold_directions_borrowed(data, target, lam, Ys)
    blocks = [A[~tr] - A[tr].mean(0) for tr in d["tr"]]
    draw = lambda: grouped_random_direction(E, frame_ids, group_sizes, rng)
    return _direction_cell(blocks, C, q, draw, perms(), concept, len(A), n_gate_null, n_token_null, return_nulls)


# ----------------------------------------------------------------------------- the two-sided verdict
#
# Deliver asks whether the class-distinguishing component reaches the label scores, and that
# transmission has two ends (docs/apply_to_your_task.md, "The two-sided verdict"):
#   concept side  specific tau: the share of the concept component lying in Q, with the gold of every
#                 other labelled variable regressed out first (C refitted), against its permutation null
#   score side    the delivered amount eta: the share of the class scores' variance carried by the
#                 concept component, by removing it from the activation and scoring through the exact
#                 readout, against a label-permutation null and a covariance null
# Delivered = both above the 99th percentile of their nulls (eta: of both of its nulls).

def onehot_other(values: list) -> np.ndarray:
    """One-hot gold of another labelled variable (a label, a list of labels, or None per item), for the
    regression of specific tau: one column per value with one level dropped (the intercept), and a
    "missing" column where an item has none (kept, with all levels, only when some item is missing)."""
    multi = any(isinstance(v, (list, tuple, set)) for v in values)
    as_set = lambda v: set() if v is None else (set(v) if multi else {v})
    levels = sorted({c for v in values for c in as_set(v)}, key=str)
    Z = np.zeros((len(values), len(levels) + 1))
    for i, v in enumerate(values):
        s = as_set(v)
        if not s:
            Z[i, -1] = 1
        for c in s:
            Z[i, levels.index(c)] = 1
    return Z[:, 1:] if Z[:, -1].sum() == 0 else Z


def residualise_on(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """A minus what an intercept and the columns of Z explain, by least squares (one fit over all items)."""
    X = np.column_stack([np.ones(len(A)), Z])
    beta, *_ = np.linalg.lstsq(X, A, rcond=None)
    return A - X @ beta


def _fold_fits(A: np.ndarray, labels, assign: np.ndarray, multi: bool, yesno: bool, n_splits: int = 4) -> list:
    """(fold index, C (D, r), P = held-out coordinates (A_ho - mean_tr) C) for every fold that has a C.
    The same fits as perceive.fit_folds (classes) and perceive.fold_directions (yes/no, `labels` 0/1)."""
    out = []
    for f, (tr, ho) in enumerate(iter_folds(assign, n_splits)):
        if yesno:
            y = np.asarray(labels, dtype=float)
            d = y[tr] @ A[tr] / y[tr].sum() - (1 - y[tr]) @ A[tr] / (1 - y[tr]).sum()
            C = (d / np.linalg.norm(d))[:, None]
        else:
            from ..concept import contrasts
            D = contrasts(A[tr], [l for l, t in zip(labels, tr) if t], multi)
            if D is None or len(D) < 2:
                continue
            C = basis(D)
        out.append((f, C, (A[ho] - A[tr].mean(0)) @ C))
    return out


def _tau_of(fits: list, Q: np.ndarray) -> float:
    return float(np.mean([((P @ (C.T @ Q)) ** 2).sum() / (P ** 2).sum() for _, C, P in fits]))


def _restricted(z: np.ndarray) -> np.ndarray:
    """Restricted log-odds l_k = z_k - logsumexp_{j != k} z_j (readout.restricted_log_odds, numpy)."""
    return np.stack([z[:, k] - np.logaddexp.reduce(np.delete(z, k, 1), 1) for k in range(z.shape[1])], 1)


def _auc_macro(score: np.ndarray, Y: np.ndarray) -> float | None:
    """Mean one-vs-rest rank AUC over the classes with both sides present."""
    out = []
    for k in range(Y.shape[1]):
        y = Y[:, k].astype(bool)
        if y.all() or not y.any():
            continue
        r = np.empty(len(y)); r[np.argsort(score[:, k], kind="stable")] = np.arange(1, len(y) + 1)
        n1 = y.sum(); out.append((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (~y).sum()))
    return float(np.mean(out)) if out else None


class ScoreSide:
    """The exact readout (readout.LabelReadout: final norm, soft-cap, log-sum-exp over each class's
    tokens) of the held-out rows of every fold, as they are and with a component P C^T removed. The
    removal is computed in closed form (C orthonormal): ||h - P C^T||^2 = ||h||^2 - 2 (h C).P + ||P||^2
    and (h - P C^T) w E^T = h w E^T - P (C^T w E^T), so a draw costs no pass over the activations."""

    def __init__(self, readout, H: np.ndarray, assign: np.ndarray, Y: np.ndarray, n_splits: int = 4):
        E, w = readout.E.numpy(), readout.w.numpy()
        self.wE = w[:, None] * E.T                                   # (D, m)
        self.cap, self.eps, self.D = readout.profile.softcap, readout.profile.eps, H.shape[1]
        self.ix = [i.numpy() for i in readout.idx]
        self.blocks = []
        for f, (tr, ho) in enumerate(iter_folds(assign, n_splits)):
            Hh = np.asarray(H[ho], dtype=np.float64)
            HwE, hh = Hh @ self.wE, (Hh ** 2).sum(1)
            z = self._z(HwE, hh)
            self.blocks.append(dict(H=Hh, HwE=HwE, hh=hh, s=z - z.mean(1, keepdims=True), l=_restricted(z),
                                    Y=np.asarray(Y)[ho], rep=f // n_splits))

    def _z(self, HwE, ss):
        Z = HwE / np.sqrt(ss / self.D + self.eps)[:, None]
        if self.cap is not None:
            Z = self.cap * np.tanh(Z / self.cap)
        return np.stack([np.logaddexp.reduce(Z[:, ix], 1) for ix in self.ix], 1)

    def removed(self, f: int, C: np.ndarray, P: np.ndarray):
        """Class logits (centred across classes) and restricted log-odds of a - P C^T on fold f's rows."""
        b = self.blocks[f]
        ss = b["hh"] - 2 * ((b["H"] @ C) * P).sum(1) + (P ** 2).sum(1)
        z = self._z(b["HwE"] - P @ (C.T @ self.wE), ss)
        return z - z.mean(1, keepdims=True), _restricted(z)

    def stats(self, fits: list, auc: bool = False) -> dict:
        """eta (the delivered amount: its share, and its split into variance and offset), the changed and the
        overturned share per fold, mean over folds; with `auc`, the macro output AUC of l(a), l(a-) and of the
        C part l(a) - l(a-), per repeat over its held-out folds, mean over repeats."""
        out, by_rep = [], {}
        for f, C, P in fits:
            b = self.blocks[f]
            sm, lm = self.removed(f, C, P)
            s = b["s"]; d = s - sm
            den = ((s - s.mean(0)) ** 2).sum(1).mean(); db = d.mean(0)
            top = np.argsort(-s, 1)[:, :2]; ix = np.arange(len(s))
            out.append(dict(eta=float((d ** 2).sum(1).mean()), eta_share=float((d ** 2).sum(1).mean() / den),
                            eta_var_share=float(((d - db) ** 2).sum(1).mean() / den),
                            eta_offset_share=float((db ** 2).sum() / den),
                            changed=float((s.argmax(1) != sm.argmax(1)).mean()),
                            overturned=float(((d[ix, top[:, 0]] - d[ix, top[:, 1]])
                                      > (s[ix, top[:, 0]] - s[ix, top[:, 1]])).mean())))
            if auc:
                r = by_rep.setdefault(b["rep"], dict(l=[], lm=[], Y=[]))
                r["l"].append(b["l"]); r["lm"].append(lm); r["Y"].append(b["Y"])
        agg = {k: float(np.mean([o[k] for o in out])) for k in out[0]}
        if auc:
            for k, part in (("auc_clean", lambda r: r["l"]), ("auc_removed", lambda r: r["lm"]),
                            ("auc_c_part", lambda r: [a - c for a, c in zip(r["l"], r["lm"])])):
                v = [_auc_macro(np.concatenate(part(r)), np.concatenate(r["Y"])) for r in by_rep.values()]
                v = [x for x in v if x is not None]
                agg[k] = float(np.mean(v)) if v else None
        return agg


def _null_summary(draws, observed) -> dict:
    x = np.asarray(draws, dtype=float)
    return dict(n=int(len(x)), p50=float(np.median(x)), p99=float(np.quantile(x, .99)),
                pctile=float(100 * (x < observed).mean()))


TWO_SIDED_READINGS = {(True, True): "delivered (both sides)", (False, True): "score-side only",
                      (True, False): "concept-side only", (False, False): "neither"}


def deliver_two_sided(A: np.ndarray, H: np.ndarray, labels, assign: np.ndarray, multi: bool, Q: np.ndarray,
                      readout, groups, rng: np.random.Generator, *, yesno: bool = False, Y=None,
                      other_labels: dict | None = None, n_perm: int = 2000, n_cov: int = 1000,
                      n_splits: int = 4, return_nulls: bool = False, borrow: dict | None = None) -> dict:
    """The revised Deliver verdict: concept side (specific tau) and score side (the delivered amount eta).

    A        (n, D) activations as perceive and deliver read them (groups and covariates regressed out)
    H        (n, D) the raw activations the readout is applied to (the model's last block)
    labels   class per item (multi-label: list of classes), or with `yesno` 0/1 per item ("yes" = 1)
    Q        readout subspace (D, r): Q_E, or for a yes/no task the one direction q_E as (D, 1)
    readout  readout.LabelReadout over the task's classes (yes/no: the yes and the no group)
    groups   group per item: labels are permuted within groups
    Y        (n, K) gold indicator over the readout's classes, for the output AUCs (default: from labels;
             yes/no: [y, 1-y])
    other_labels  {name: label or list of labels per item (None = missing)}: every other labelled
             variable; A is further regressed on their one-hot gold (intercept, one fit over all items)
             for specific tau, C refitted. None: specific tau is the ladder's tau
    n_perm   label permutations (shared by specific tau and eta; 2,000 as in the paper)
    n_cov    covariance-null draws for eta (1,000 as in the paper)
    borrow   a per-language cell: dict(data=perceive.group_data(...) over every language, each prepared as
             its own scope, target=<language>, rng_others=<Generator>, lam=BORROW_LAMBDA): C is partially
             pooled across languages (perceive.fit_folds_borrowed) as in the ladder's per-language cells.
             A, H, labels, assign and Y are then the target's rows in data[target] order; `groups` is not
             used (one language); a null draw permutes the target's labels with `rng` and every other
             language's with `rng_others`. `other_labels` is then {language: {name: values}}.

    Per fold, with that fold's C and the held-out coordinates P = (A_ho - mean_tr) C, the C component is
    removed from the raw activation, a- = h - P C^T, and both are scored through the exact readout
    (class logits centred across classes, s); d = s(a) - s(a-):
      eta_share   E||d||^2 / E||s(a) - mean s||^2 (per fold, mean over folds); eta_var_share + eta_offset_share
                  = eta_share (it can exceed 1: the readout of the mean is not the mean readout)
      changed     share of held-out items whose argmax changes          (description)
      overturned  share whose top-minus-second margin is overturned      (description)
      auc_*       macro output AUC of l(a), l(a-) and of the C part      (description)
    For a yes/no task the class scores are the yes and no groups' logits, so eta is the share of the
    variance of their difference carried by C.
    Nulls for eta: labels permuted within groups (C refitted; the same draws as specific tau's null) and
    the covariance null (per fold, r directions drawn from N(0, Cov(A_tr)), orthonormalised; n_cov draws).
    Cost: n_perm refits of C (as the ladder's permutation null) plus n_cov cheap draws; the readout of a
    removal is closed-form (ScoreSide), so the score side adds little to the refits."""
    n = len(A)
    grp = np.zeros(n, int) if groups is None else np.asarray(groups)
    if Y is None:
        if yesno:
            y = np.asarray(labels, dtype=float); Y = np.column_stack([y, 1 - y])
        else:
            from ..concept import indicator
            Y = indicator(labels, readout_classes(readout, labels, multi), multi)
    sc = ScoreSide(readout, H, assign, Y, n_splits)
    if borrow is None:
        fit = lambda A_, lp: _fold_fits(A_, lp, assign, multi, yesno, n_splits)
        fits = fit(A, labels)
        A_s = (A if not other_labels
               else residualise_on(A, np.column_stack([onehot_other(list(v)) for v in other_labels.values()])))
        spec_fits = fits if not other_labels else fit(A_s, labels)
    else:
        from ..concept import BORROW_LAMBDA
        data, target = borrow["data"], borrow["target"]
        lam = borrow.get("lam", BORROW_LAMBDA)
        if len(data[target]["A"]) != n:
            raise ValueError("borrow: A must hold the target's rows (data[target])")
        keep = None if yesno else data[target]["Y"].sum(0) > 0        # classes the target has
        fit = lambda d, Ys: _fold_fits_borrowed(d, target, multi, yesno, keep, lam, Ys)
        fits = fit(data, None)
        if fits is None:
            raise ValueError("borrow: a fold of the target has no direction")
        data_s = data
        if other_labels:
            data_s = {g: dict(d, A=residualise_on(d["A"], np.column_stack([onehot_other(list(v))
                                                                            for v in other_labels[g].values()])))
                      for g, d in data.items()}
        spec_fits = fits if not other_labels else fit(data_s, None)
    tau = _tau_of(fits, Q)
    obs = sc.stats(fits, auc=True)
    spec_tau = _tau_of(spec_fits, Q)
    by_grp = [np.where(grp == g)[0] for g in sorted(set(grp.tolist()))]
    perm_tau, perm = [], []
    for _ in range(n_perm):
        if borrow is None:
            p = np.arange(n)
            for i in by_grp:
                p[i] = i[rng.permutation(len(i))]
            lp = np.asarray(labels)[p] if yesno else [labels[j] for j in p]
            pf = fit(A, lp)
            ps = pf if not other_labels else fit(A_s, lp)
        else:
            Ys = {g: d["Y"][(rng if g == target else borrow["rng_others"]).permutation(len(d["Y"]))]
                  for g, d in sorted(data.items())}
            pf = fit(data, Ys)
            ps = pf if not other_labels else fit(data_s, Ys)
        if pf is None or ps is None or len(pf) != len(fits):   # a permuted fold without a C: the draw is dropped
            continue
        perm.append(sc.stats(pf))
        perm_tau.append(_tau_of(ps, Q))
    cov = []
    folds = list(iter_folds(assign, n_splits))
    for _ in range(n_cov):
        cf = []
        for f, C, _ in fits:
            tr, ho = folds[f]
            mu = A[tr].mean(0)
            B, _ = np.linalg.qr((rng.standard_normal((C.shape[1], int(tr.sum()))) @ (A[tr] - mu)).T)
            cf.append((f, B, (A[ho] - mu) @ B))
        cov.append(sc.stats(cf))
    st = _null_summary(perm_tau, spec_tau)
    st.update(interval=pvalue_interval(np.asarray(perm_tau), spec_tau))
    SIDE = ("eta_share", "changed", "overturned")
    nulls = {k: dict(permutation=_null_summary([d[k] for d in perm], obs[k]),
                     covariance=_null_summary([d[k] for d in cov], obs[k])) for k in SIDE}
    concept_side = bool(st["pctile"] > 99)
    score_side = bool(nulls["eta_share"]["permutation"]["pctile"] > 99
                      and nulls["eta_share"]["covariance"]["pctile"] > 99)
    residualised_on = ([] if not other_labels else
                       list(other_labels if borrow is None else other_labels[borrow["target"]]))
    out = dict(tau=tau, specific_tau=spec_tau, specific_tau_null=st,
               residualised_on=residualised_on, borrowed=borrow is not None,
               observed=obs, nulls=nulls, ranks=[int(C.shape[1]) for _, C, _ in fits], n_folds=len(fits),
               n_perm=len(perm), n_perm_dropped=n_perm - len(perm), n_cov=n_cov,
               concept_side=concept_side, score_side=score_side, delivered=concept_side and score_side,
               reading=TWO_SIDED_READINGS[(concept_side, score_side)])
    if return_nulls:
        out["draws"] = dict(specific_tau=np.asarray(perm_tau),
                            **{f"perm_{k}": np.array([d[k] for d in perm]) for k in SIDE},
                            **{f"cov_{k}": np.array([d[k] for d in cov]) for k in SIDE})
    return out


def _fold_fits_borrowed(data: dict, target, multi: bool, yesno: bool, keep, lam: float, Ys: dict | None):
    """_fold_fits for one language with the contrast partially pooled across languages
    (perceive.fit_folds_borrowed / fold_directions_borrowed); None if a fold has no direction."""
    from .perceive import fit_folds_borrowed, fold_directions_borrowed
    A, trs = data[target]["A"], data[target]["tr"]
    if yesno:
        dirs = fold_directions_borrowed(data, target, lam, Ys)
        if dirs is None:
            return None
        return [(f, d[:, None], (A[~tr] - A[tr].mean(0)) @ d[:, None]) for f, (d, tr) in enumerate(zip(dirs, trs))]
    fits, dirs = fit_folds_borrowed(data, target, multi, keep, lam, Ys)
    return [(f, ff.C, ff.coords) for ff, (f, _, _) in zip(fits, dirs)]



def readout_classes(readout, labels, multi: bool) -> list:
    """The class order of a readout's scores: its `classes` attribute when present, else sorted labels."""
    cls = getattr(readout, "classes", None)
    return list(cls) if cls is not None else sorted({c for l in labels for c in (l if multi else [l])})
