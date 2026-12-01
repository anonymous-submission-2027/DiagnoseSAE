"""Does the state at a marked value expression carry the foundations invoked ELSEWHERE in the same snippet?
Per foundation f, over spans whose own foundation is not f:
  elsewhere(f): f is annotated at another expression of the same snippet;  nowhere(f): f is not in the snippet.
Test A (direction transfer): the direction fitted on own-f vs not-own-f (training folds) projects held-out spans; AUC
  of elsewhere vs nowhere, within genre, pair-weighted.  (Reference: the same direction's own-f AUC.)
Test B (direct): a direction fitted on elsewhere vs nowhere (training folds, own != f), held-out AUC within genre, with a
  permutation null (labels shuffled within genre among own != f spans).
Answer side (yes/no arm for f): share of "Ja" answers (Ja - Nein margin > 0) among elsewhere vs nowhere spans.
Activations residualised on genre + log tokens (library folds.residualise); folds = assign.npy (by instance)."""
import json, sys
from pathlib import Path
import numpy as np
# Usage: python bundle_test.py <span run folder>  (reads <folder>/npz/{spans.json,assign.npy,<arm>.npz},
# writes <folder>/results/bundle/bundle_test.json)
S = Path(sys.argv[1])
from diagnose_sae.folds import residualise, iter_folds
from diagnose_sae.stats import strat_auc

N_PERM = 500
rng = np.random.default_rng(0)
spans = json.load(open(S / "npz/spans.json"))
assign = np.load(S / "npz/assign.npy")
F = ["Fürsorge", "Fairness", "Loyalität", "Autorität", "Reinheit", "Freiheit"]
inst = np.array([s["instance"] for s in spans]); genre = np.array([s["genre"] for s in spans])
own = {f: np.array([f in s["foundations"] for s in spans]) for f in F}
inst_f = {}
for s in spans:
    inst_f.setdefault(s["instance"], set()).update(s["foundations"])
# elsewhere: f in another expression of the snippet (own excluded by construction of the subset own != f)
elsewhere = {f: np.array([(f in inst_f[s["instance"]]) and (f not in s["foundations"]) for s in spans]) for f in F}

def direction(A, y):
    return A[y].mean(0) - A[~y].mean(0)

def idx(m):
    return np.where(m)[0] if m.dtype == bool else m

def fold_auc(A, y_fit, y_eval, mask_eval, strata):
    """mean over the 12 folds: fit on training rows (all rows), evaluate on held-out rows & mask_eval."""
    out = []
    for r in range(assign.shape[1]):
        for tr, ho in iter_folds(assign[:, r:r + 1], 4):
            tr, ho = idx(tr), idx(ho)
            c = direction(A[tr], y_fit[tr]); c /= np.linalg.norm(c)
            m = ho[mask_eval[ho]] if mask_eval is not None else ho
            if y_eval[m].sum() < 5 or (~y_eval[m]).sum() < 5: continue
            out.append(strat_auc(y_eval[m].astype(int), A[m] @ c, strata[m])[0])
    return float(np.mean(out)) if out else float("nan"), len(out)

def fold_auc_direct(A, y, mask, strata):
    out = []
    for r in range(assign.shape[1]):
        for tr, ho in iter_folds(assign[:, r:r + 1], 4):
            tr, ho = idx(tr), idx(ho)
            trm, hom = tr[mask[tr]], ho[mask[ho]]
            if y[trm].sum() < 5 or y[hom].sum() < 5 or (~y[hom]).sum() < 5: continue
            c = direction(A[trm], y[trm]); c /= np.linalg.norm(c)
            out.append(strat_auc(y[hom].astype(int), A[hom] @ c, strata[hom])[0])
    return float(np.mean(out)) if out else float("nan")

def permute_within(y, strata, mask):
    yp = y.copy()
    for g in np.unique(strata[mask]):
        idx = np.where(mask & (strata == g))[0]
        yp[idx] = y[idx][rng.permutation(len(idx))]
    return yp

results = {}
for arm in ["multi"] + [f"yn_{f}" for f in F]:
    z = np.load(S / f"npz/{arm}.npz", allow_pickle=True)
    A = residualise(z["A"].astype(np.float64), groups=genre, covariates=[np.log(z["n_tok"])])
    fs = F if arm == "multi" else [arm[3:]]
    for f in fs:
        mask = ~own[f]                       # spans whose own foundation is not f
        y_el = elsewhere[f]
        n_el, n_no = int((mask & y_el).sum()), int((mask & ~y_el).sum())
        auc_own, _ = fold_auc(A, own[f], own[f], None, genre)
        auc_transfer, nf = fold_auc(A, own[f], y_el, mask, genre)
        auc_direct = fold_auc_direct(A, y_el, mask, genre)
        null = []
        for _ in range(N_PERM):
            null.append(fold_auc_direct(A, permute_within(y_el, genre, mask), mask, genre))
        null = np.array(null); null = null[~np.isnan(null)]
        pct = float(100 * (null < auc_direct).mean()) if len(null) else float("nan")
        row = dict(arm=arm, foundation=f, n_elsewhere=n_el, n_nowhere=n_no, auc_own_direction_on_own=auc_own,
                   auc_own_direction_elsewhere_vs_nowhere=auc_transfer, auc_direct_elsewhere_vs_nowhere=auc_direct,
                   direct_null_p50=float(np.median(null)), direct_null_p99=float(np.quantile(null, 0.99)), direct_pctile=pct)
        if arm != "multi":
            L = z["class_logits"]; ja = L[:, 0] - L[:, 1] > 0   # classes [Ja, Nein]
            row.update(yes_rate_elsewhere=float(ja[mask & y_el].mean()), yes_rate_nowhere=float(ja[mask & ~y_el].mean()),
                       yes_rate_own=float(ja[own[f]].mean()))
        results[f"{arm}/{f}"] = row
        print(f"{arm:13s} {f:10s} n el/no {n_el:4d}/{n_no:4d}  own-dir AUC own {auc_own:.3f}  own-dir elsewhere {auc_transfer:.3f}  direct {auc_direct:.3f} (null p50 {row['direct_null_p50']:.3f} p99 {row['direct_null_p99']:.3f}, pct {pct:.1f})"
              + (f"  yes-rate own {row['yes_rate_own']:.2f} elsewhere {row['yes_rate_elsewhere']:.2f} nowhere {row['yes_rate_nowhere']:.2f}" if arm != "multi" else ""), flush=True)
out = S / "results" / "bundle"; out.mkdir(parents=True, exist_ok=True)
json.dump({"_spec": __doc__, "n_perm": N_PERM, "results": results}, open(out / "bundle_test.json", "w"), indent=1, ensure_ascii=False)
print("wrote", out / "bundle_test.json")
