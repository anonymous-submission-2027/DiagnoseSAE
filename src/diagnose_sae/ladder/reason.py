"""Reason: which SAE features carry the concept's effect on the answer?

The target is the concept swap of the decide rung (decide.py): its class-specific
effect on held-out items. Everything here asks how much of that effect a small set of
SAE features recovers, and which features those are.

  ceiling       h = h_hat + e (reconstruction + error). The swap's change P_C(h_i - h_j)
                splits exactly into an SAE part P_C(h_hat_i - h_hat_j) and an
                error part P_C(e_i - e_j); the effect of each part alone, relative to
                the full swap, bounds what any feature intervention can recover.
  completeness  patch the top-k features of an order from the donor,
                delta_S = sum_{f in S} (z_i,f - z_j,f) W_dec[f], and score its
                class-specific effect (same donors, same matched control) as a share of
                the full swap's. Unprojected (whole decoder rows) and projected onto C.
  orders        fitted on each fold's training part, scored on its held-out part:
                  probe    an external order (e.g. a linear probe's importances)
                  writer   spread across classes of the logit the normed decoder row
                           gives the label rows
                  attrib   class-conditional attribution J_i . (z_i,f - zbar_f) W_dec[f],
                           J_i the exact Jacobian of the readout
                  compose  how much the feature's class-conditional activation moves the
                           residual along each class's contrast inside C (no readout)
                  random   features matched to the attrib set's activation frequency
  ablation      cumulative mean-ablation of the top-12 of an order against decoys (per
                real feature, the active latent with the closest activation at that
                position); excess = decoy change - real change in the gold log-odds.

Everything runs on stored activations and latents with the exact final-layer readout
(readout.py). See the paper (Sections 3 and 6).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from ..concept import basis, contrasts
from ..stats import boot_ci, set_lo

ORDERS = ("probe", "writer", "attrib", "compose", "random")


class BoundReadout:
    """A readout with its item-specific constants bound, in the three forms the reason
    rung needs.

    score(X, i)          restricted log-odds (rows of X) for item i, or per row if i is
                         an index array
    score_torch(X, idx)  the same, differentiable in X (a torch tensor), for items idx
    E_cls, w             per-class label rows (K, d) and the final norm's weight (d,)
    """

    def __init__(self, ro, tails: np.ndarray | None = None):
        self.ro, self.tails = ro, tails
        self.E_cls, self.w = ro.E_cls.numpy(), ro.w.numpy()

    def score(self, X, i) -> np.ndarray:
        return self.ro.np(X) if self.tails is None else self.ro.np(X, self.tails[i])

    def score_torch(self, X: torch.Tensor, idx) -> torch.Tensor:
        return self.ro(X) if self.tails is None else self.ro(X, torch.as_tensor(self.tails[idx]))


# ----------------------------------------------------------------------------- orders

def candidates(Z_tr, min_freq: float = 0.01) -> np.ndarray:
    """Features active on at least `min_freq` of the training items."""
    return np.where(np.asarray((Z_tr > 0).mean(0)).ravel() >= min_freq)[0]


def writer_scores(W_c: np.ndarray, A_tr: np.ndarray, E_cls: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Class spread (max - min over classes) of the logit each decoder row gives the
    label rows through the final norm, at the mean item's norm scale. The spread, not
    the mean: a feature that writes every label equally carries no class information."""
    scale = float(np.sqrt(np.mean(np.mean(A_tr ** 2, 1))))
    wl = (W_c * w / scale) @ E_cls.T
    return wl.max(1) - wl.min(1)


def attribution_scores(A_tr: np.ndarray, dz: np.ndarray, W_c: np.ndarray, Y_tr: np.ndarray,
                       score_torch: Callable) -> np.ndarray:
    """Class-conditional attribution. A feature's contribution to class k's log-odds on
    item n is J_n,k . (z_n,f - zbar_f) W_dec[f]; its score sums over classes the
    |mean over items of class k - mean over the other items|. dz = z - zbar (n, m)."""
    Xt = torch.tensor(A_tr, requires_grad=True)
    out = score_torch(Xt)
    J = np.stack([torch.autograd.grad(out[:, k].sum(), Xt, retain_graph=True)[0].numpy()
                  for k in range(Y_tr.shape[1])], 1)                          # (n, K, d)
    contrib = np.einsum("nkd,md->nkm", J, W_c) * dz[:, None, :]
    score = np.zeros(W_c.shape[0])
    for k in range(Y_tr.shape[1]):
        m = Y_tr[:, k]
        if m.any() and (~m).any():
            score += np.abs(contrib[m, k, :].mean(0) - contrib[~m, k, :].mean(0))
    return score


def compose_scores(A_tr: np.ndarray, dz: np.ndarray, W_c: np.ndarray, Y_tr: np.ndarray,
                   C: np.ndarray) -> np.ndarray:
    """Which features make up C's class separation, without the readout: u_k is class k's
    mean contrast projected into C (unit length); a feature scores by
    |class-conditional mean activation difference x W_dec[f] . u_k|, summed over k."""
    sc = np.zeros(W_c.shape[0])
    for k in range(Y_tr.shape[1]):
        m = Y_tr[:, k]
        if m.any() and (~m).any():
            dk = A_tr[m].mean(0) - A_tr[~m].mean(0)
            uk = C @ (C.T @ dk); uk /= max(np.linalg.norm(uk), 1e-12)
            sc += np.abs((dz[m].mean(0) - dz[~m].mean(0)) * (W_c @ uk))
    return sc


def matched_random(ref: np.ndarray, cand: np.ndarray, freq: np.ndarray,
                   rng: np.random.Generator) -> list[int]:
    """For each feature of `ref`, the unused candidate outside `ref` with the closest
    activation frequency (random tie-break)."""
    out, used, top = [], set(), set(ref)
    for f in ref:
        pool = [g for g in cand if g not in used and g not in top]
        g = pool[int(np.argmin(np.abs(freq[pool] - freq[f]) + 1e-9 * rng.random(len(pool))))]
        out.append(g); used.add(g)
    return out


def fit_orders(A_tr, Z_tr, Y_tr, C, W_dec, readout: BoundReadout, idx_tr, freq, rng, K: int,
               probe: list[int] | None = None, min_freq: float = 0.01) -> dict[str, list[int]]:
    """The top-K features of every order on one fold's training part."""
    cand = candidates(Z_tr, min_freq)
    W_c = W_dec[cand]
    dz = np.asarray(Z_tr[:, cand].todense()) - np.asarray(Z_tr[:, cand].mean(0)).ravel()
    writer = cand[np.argsort(-writer_scores(W_c, A_tr, readout.E_cls, readout.w))]
    attrib = cand[np.argsort(-attribution_scores(A_tr, dz, W_c, Y_tr,
                                                 lambda X: readout.score_torch(X, idx_tr)))]
    compose = cand[np.argsort(-compose_scores(A_tr, dz, W_c, Y_tr, C))]
    orders = {"writer": [int(f) for f in writer[:K]], "attrib": [int(f) for f in attrib[:K]],
              "compose": [int(f) for f in compose[:K]],
              "random": [int(f) for f in matched_random(attrib[:K], cand, freq, rng)]}
    if probe is not None:
        orders = {"probe": [int(f) for f in probe[:K]], **orders}
    return orders


# ----------------------------------------------------------------------------- completeness

def _donor_pools(i, gsets, grp, multi, min_overlap_fallback, control_needs_overlap):
    """Swap donors (another class) and control candidates (the same class, or the
    highest label overlap) for item i, as in decide.concept_swap; None to skip i."""
    gi = gsets[i]
    other = np.array([j for j in range(len(gsets)) if j != i and grp[j] != grp[i]])
    if not len(other):
        return None
    if multi:
        diff = [j for j in other if not (gi & gsets[j])]
        if not diff and min_overlap_fallback:
            ov = np.array([len(gi & gsets[j]) for j in other])
            diff = list(other[ov == ov.min()])
        jac = np.array([len(gi & gsets[j]) / len(gi | gsets[j]) for j in other])
        if control_needs_overlap and jac.max() == 0:
            return None
        same = other[jac == jac.max()]
    else:
        diff = [j for j in other if gsets[j] != gi]
        same = np.array([j for j in other if gsets[j] == gi])
    if not len(diff) or not len(same):
        return None
    return diff, same


def completeness(A: np.ndarray, Z, W_dec: np.ndarray, b_dec: np.ndarray, gold: list[list[int]],
                 assign: np.ndarray, multi: bool, readout: BoundReadout, rng: np.random.Generator,
                 K: int = 50, n_donors: int = 5, repeat: int = 0, n_splits: int = 4,
                 probe: list | None = None, groups: np.ndarray | None = None,
                 min_overlap_fallback: bool = True, control_needs_overlap: bool = False,
                 unit: str = "pair", min_freq: float = 0.01, Cs: list | None = None) -> dict:
    """The reconstruction ceiling, feature orders and completeness curves on held-out items.

    A      (n, d) activations (float64), Z (n, d_sae) CSR latents of the same rows
    gold   gold class indices per item; multi: multi-label (C from one-vs-rest contrasts)
    probe  an external feature order to score alongside the fitted ones: one list, or one per split
    Cs     C per split, fitted elsewhere (decide.borrowed_bases); default from the split's own items
    groups, min_overlap_fallback, control_needs_overlap, unit: as in decide.concept_swap
    Returns completeness[order] (and order + '_C', projected onto C) as a curve over
    k = 1..K, relative to the concept swap's class-specific effect, and the per-fold
    orders."""
    n, n_cls = len(A), 1 + max(c for g in gold for c in g)
    grp = np.arange(n) if groups is None else np.asarray(groups)
    gsets = [set(g) if multi else g[0] for g in gold]
    Y = np.zeros((n, n_cls), bool)
    for r, g in enumerate(gold):
        Y[r, g] = True
    Hhat = np.asarray(Z @ W_dec) + b_dec
    Err = A - Hhat
    freq = np.asarray((Z > 0).mean(0)).ravel()
    energy, owner = [], []
    eff = {m: [] for m in ("concept", "dict_part", "err_part")}
    names = ORDERS if probe is not None else ORDERS[1:]
    comp = {m + v: [] for m in names for v in ("", "_C")}
    fold_orders = {m: [] for m in names if m != "random"}
    for s in range(n_splits):
        tr = assign[:, repeat] != s
        held, trn = np.where(~tr)[0], np.where(tr)[0]
        if Cs is None:
            D = contrasts(A[tr].astype(np.float32), [gold[i] if multi else gold[i][0] for i in trn], multi)
            C = basis(D).astype(np.float64)
        else:
            C = Cs[s]
        Hc = (A[held] - A[tr].mean(0)) @ C
        Ec = (Err[held] - Err[tr].mean(0)) @ C
        energy.append(((Ec ** 2).sum(), (Hc ** 2).sum()))
        pr = probe[s] if probe is not None and isinstance(probe[0], (list, tuple, np.ndarray)) else probe
        orders = fit_orders(A[trn], Z[trn], Y[trn], C, W_dec, readout, trn, freq, rng, K, pr, min_freq)
        for m in fold_orders:
            fold_orders[m].append(orders[m])
        P = lambda v: C @ (C.T @ v)
        AC = A @ C
        for i in held:
            pools = _donor_pools(i, gsets, grp, multi, min_overlap_fallback, control_needs_overlap)
            if pools is None:
                continue
            diff, same = pools
            ns = np.linalg.norm(AC[i] - AC[same], axis=1)
            clean = readout.score(A[i][None], i)
            for jd in rng.choice(diff, size=min(n_donors, len(diff)), replace=False):
                jd = int(jd)
                dd = P(A[i] - A[jd])
                js = int(same[np.argmin(np.abs(ns - np.linalg.norm(dd)))])
                Gd = gold[jd]
                base = set_lo(clean, Gd)[0]

                def spec(delta_d, delta_s):
                    sl = set_lo(readout.score(np.stack([A[i] - delta_d, A[i] - delta_s]), i), Gd)
                    return (sl[0] - base) - (sl[1] - base)
                eff["concept"].append(spec(dd, P(A[i] - A[js])))
                eff["dict_part"].append(spec(P(Hhat[i] - Hhat[jd]), P(Hhat[i] - Hhat[js])))
                eff["err_part"].append(spec(P(Err[i] - Err[jd]), P(Err[i] - Err[js])))
                owner.append(i)
                zi, zd, zs = (np.asarray(Z[q].todense()).ravel() for q in (i, jd, js))
                for m, od in orders.items():
                    od = np.array(od)
                    cd = np.cumsum((zi[od] - zd[od])[:, None] * W_dec[od], 0)   # (K, d) cumulative patches
                    cs = np.cumsum((zi[od] - zs[od])[:, None] * W_dec[od], 0)
                    kk = len(od)
                    sl = set_lo(readout.score(np.concatenate([A[i] - cd, A[i] - cs]), i), Gd)
                    comp[m].append((sl[:kk] - base) - (sl[kk:] - base))
                    sl = set_lo(readout.score(np.concatenate([A[i] - (cd @ C) @ C.T, A[i] - (cs @ C) @ C.T]), i), Gd)
                    comp[m + "_C"].append((sl[:kk] - base) - (sl[kk:] - base))
    concept, owner = float(np.mean(eff["concept"])), np.array(owner)
    x = np.array(eff["concept"])
    ci = boot_ci([x[owner == u].mean() for u in np.unique(owner)] if unit == "item" else x)
    return {"n": n, "fvu": float(((Err - Err.mean(0)) ** 2).sum() / ((A - A.mean(0)) ** 2).sum()),
            "concept_specific": concept, "concept_specific_ci": ci, "ci_unit": unit,
            "ceiling_energy_share": float(1 - sum(e for e, _ in energy) / sum(t for _, t in energy)),
            "dict_part_rel": float(np.mean(eff["dict_part"]) / concept),
            "err_part_rel": float(np.mean(eff["err_part"]) / concept),
            "completeness": {m: (np.mean(v, 0) / concept).tolist() for m, v in comp.items()},
            "fold_orders": fold_orders, "n_pairs": int(len(x)),
            "items_tested": int(len(np.unique(owner))), "n_donors": n_donors}


def consensus(fold_orders: list[list[int]], top: int = 12) -> tuple[list[int], dict[int, int]]:
    """Features in the most folds' top-`top`, ties broken by mean rank; and the fold
    count of every feature seen."""
    cnt, rank = {}, {}
    for od in fold_orders:
        for r, f in enumerate(od[:top]):
            cnt[f] = cnt.get(f, 0) + 1; rank.setdefault(f, []).append(r)
    return sorted(cnt, key=lambda f: (-cnt[f], np.mean(rank[f])))[:top], cnt


# ----------------------------------------------------------------------------- ablation

def decoys(z: np.ndarray, real: list[int]) -> list[int]:
    """Per real feature, the latent active at this position (outside the real set) with
    the closest activation, without replacement; shorter than `real` when the pool runs out."""
    excl = set(real)
    pool = [f for f in np.nonzero(z > 0)[0].tolist() if f not in excl]
    pv = z[pool].astype(float).copy(); out = []
    for f in real[:len(pool)]:
        j = int(np.argmin(np.abs(pv - z[f])))
        out.append(pool[j]); pv[j] = np.inf
    return out


def ablation_excess(A: np.ndarray, Z, W_dec: np.ndarray, gold: list[list[int]], fold: np.ndarray,
                    orders: dict, readout: BoundReadout, K: int = 12, z_mean: np.ndarray | None = None,
                    chunk: int = 4096, independent: bool = False) -> dict:
    """Cumulative mean-ablation of the top-K features, k = 1..K:
        h' = h - sum_{f <= k} (z_f - E[z_f]) W_dec[f],
    against decoys ablated the same way; excess(k) = decoy change - real change in the
    gold (set) log-odds, so positive means the real features matter more than
    activation-matched ones.

    orders[arm] is a feature list (one order for every item) or a list of per-fold
    lists indexed by `fold` (each item uses the order fitted without it). Items with
    fewer than K features or decoys are skipped (counted in n_short). z_mean: E[z_f], default
    over the rows of Z. Per-item values under `items`.

    independent=True removes one feature at a time, h'_f = h - (z_f - E[z_f]) W_dec[f], and
    excess(k) is the running sum of the single-feature excesses: what the set would be worth if
    its features did not interact (independent minus cumulative = their redundancy)."""
    E = np.asarray(Z.mean(0)).ravel() if z_mean is None else z_mean
    res = {}
    for arm, od in orders.items():
        per_fold = isinstance(od[0], (list, tuple, np.ndarray))
        X, doc, kept, short = [], [], [], 0
        for i in range(len(A)):
            real = list((od[int(fold[i])] if per_fold else od)[:K])
            z = np.asarray(Z[i].todense()).ravel()
            null = decoys(z, real)
            if len(real) < K or len(null) < K:
                short += 1; continue
            amt = lambda fs: (z[fs] - E[fs])[:, None] * W_dec[fs]
            acc = (lambda d: d) if independent else (lambda d: np.cumsum(d, 0))
            X.append(np.concatenate([A[i][None], A[i] - acc(amt(real)), A[i] - acc(amt(null))]))
            doc += [i] * (2 * K + 1); kept.append(i)
        X, doc = np.concatenate(X), np.array(doc)
        LO = np.concatenate([readout.score(X[a:a + chunk], doc[a:a + chunk]) for a in range(0, len(X), chunk)])
        LO = LO.reshape(len(kept), 2 * K + 1, -1)
        ex, rc, nc, per = [], [], [], []
        for r, i in enumerate(kept):
            lo = set_lo(LO[r], gold[i])
            real, null = lo[1:K + 1] - lo[0], lo[K + 1:] - lo[0]
            per.append(lo[K + 1:] - lo[1:K + 1])
            ex.append(np.cumsum(per[-1]) if independent else per[-1])
            rc.append(real.sum() if independent else real[-1]); nc.append(null.sum() if independent else null[-1])
        ex = np.array(ex)
        res[arm] = {"n": len(ex), "n_short": short, "excess_k": ex.mean(0).tolist(), "excess": float(ex[:, -1].mean()),
                    "excess_ci": boot_ci(ex[:, -1]), "real_change": float(np.mean(rc)),
                    "decoy_change": float(np.mean(nc)), "items": {"item": np.array(kept), "excess_k": ex}}
        if independent:
            res[arm]["excess_per_rank"] = np.mean(per, 0).tolist()
    return res
