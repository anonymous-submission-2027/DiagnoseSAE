"""Three readings of the bundle result.
(1) Gold co-occurrence: lift of foundation pairs within snippets (how the texts are annotated).
(2) Context reading, own foundation held fixed: elsewhere(f) vs nowhere(f) among spans with own != f, strata =
    genre x own foundation (first annotated), direct direction, permutation null within strata. If the AUC stays
    above the null, the state carries f when an f expression is present elsewhere in the snippet beyond what the
    marked expression's own foundation predicts.
(3) Internalised co-occurrence: among nowhere(f) spans only (no f expression anywhere), the mean projection on the
    own-f direction (fitted on own-f vs not, training folds) by the span's own foundation g, against the gold lift
    of (f, g). Spearman over the (f, g) pairs: does the f direction rise for own foundations that co-occur with f in
    the gold even when no f text is present?
Six-way arm (multi.npz) and the yes/no arm of each f."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
# Usage: python bundle_test2.py <span run folder>  (reads <folder>/npz/{spans.json,assign.npy,<arm>.npz},
# writes <folder>/results/bundle/bundle_test2.json)
S = Path(sys.argv[1])
from diagnose_sae.folds import residualise, iter_folds
from diagnose_sae.stats import strat_auc

N_PERM = 500
rng = np.random.default_rng(1)
spans = json.load(open(S / "npz/spans.json")); assign = np.load(S / "npz/assign.npy")
F = ["Fürsorge", "Fairness", "Loyalität", "Autorität", "Reinheit", "Freiheit"]
genre = np.array([s["genre"] for s in spans]); own1 = np.array([s["foundations"][0] for s in spans])
own = {f: np.array([f in s["foundations"] for s in spans]) for f in F}
inst_f = {}
for s in spans: inst_f.setdefault(s["instance"], set()).update(s["foundations"])
elsewhere = {f: np.array([(f in inst_f[s["instance"]]) and (f not in s["foundations"]) for s in spans]) for f in F}
idx = lambda m: np.where(m)[0] if m.dtype == bool else m

# (1) gold co-occurrence lift at the snippet level
inst = sorted(inst_f); P = {f: np.mean([f in inst_f[i] for i in inst]) for f in F}
lift = {f: {g: (np.mean([(f in inst_f[i]) and (g in inst_f[i]) for i in inst]) / (P[f] * P[g]) if f != g else None) for g in F} for f in F}
print("(1) gold lift P(f,g)/P(f)P(g) over", len(inst), "snippets")
print("      " + " ".join(f"{g[:5]:>6s}" for g in F))
for f in F: print(f"{f[:5]:6s}" + " ".join(f"{lift[f][g]:6.2f}" if lift[f][g] is not None else "     -" for g in F))

def direction(A, y): return A[y].mean(0) - A[~y].mean(0)
def direct_auc(A, y, mask, strata):
    out = []
    for r in range(assign.shape[1]):
        for tr, ho in iter_folds(assign[:, r:r + 1], 4):
            tr, ho = idx(tr), idx(ho); trm, hom = tr[mask[tr]], ho[mask[ho]]
            if y[trm].sum() < 5 or y[hom].sum() < 5 or (~y[hom]).sum() < 5: continue
            c = direction(A[trm], y[trm]); c /= np.linalg.norm(c)
            out.append(strat_auc(y[hom].astype(int), A[hom] @ c, strata[hom])[0])
    return float(np.mean(out)) if out else float("nan")
def permute_within(y, strata, mask):
    yp = y.copy()
    for g in np.unique(strata[mask]):
        i = np.where(mask & (strata == g))[0]; yp[i] = y[i][rng.permutation(len(i))]
    return yp

res = {"lift": lift, "context_own_fixed": {}, "internalised": {}}
strata_go = np.array([g + "|" + o for g, o in zip(genre, own1)])
for arm in ["multi"] + [f"yn_{f}" for f in F]:
    z = np.load(S / f"npz/{arm}.npz", allow_pickle=True)
    A = residualise(z["A"].astype(np.float64), groups=genre, covariates=[np.log(z["n_tok"])])
    for f in (F if arm == "multi" else [arm[3:]]):
        mask = ~own[f]; y = elsewhere[f]
        a = direct_auc(A, y, mask, strata_go)
        null = np.array([direct_auc(A, permute_within(y, strata_go, mask), mask, strata_go) for _ in range(N_PERM)])
        null = null[~np.isnan(null)]
        pct = float(100 * (null < a).mean())
        res["context_own_fixed"][f"{arm}/{f}"] = dict(auc=a, null_p50=float(np.median(null)), null_p99=float(np.quantile(null, .99)), pctile=pct)
        print(f"(2) {arm:13s} {f:10s} elsewhere vs nowhere, own fixed: AUC {a:.3f} (null p50 {np.median(null):.3f} p99 {np.quantile(null, .99):.3f}, pct {pct:.1f})", flush=True)
        # (3) projections of nowhere(f) spans on the own-f direction, by own foundation g
        proj = np.full(len(A), np.nan)
        for r in range(assign.shape[1]):
            for tr, ho in iter_folds(assign[:, r:r + 1], 4):
                tr, ho = idx(tr), idx(ho); c = direction(A[tr], own[f][tr]); c /= np.linalg.norm(c)
                p = A[ho] @ c; proj[ho] = np.where(np.isnan(proj[ho]), p, (proj[ho] + p))   # summed over repeats
        proj /= assign.shape[1]
        nowhere = mask & ~elsewhere[f]
        by_g = {g: float(np.nanmean(proj[nowhere & (own1 == g)])) for g in F if g != f and (nowhere & (own1 == g)).sum() >= 10}
        pairs = [(by_g[g], lift[f][g]) for g in by_g]
        rho = spearmanr([p for p, _ in pairs], [l for _, l in pairs]).correlation if len(pairs) >= 4 else float("nan")
        res["internalised"][f"{arm}/{f}"] = dict(mean_proj_by_own={g: by_g[g] for g in by_g}, n_by_own={g: int((nowhere & (own1 == g)).sum()) for g in by_g}, lift={g: lift[f][g] for g in by_g}, spearman=float(rho))
        print(f"(3) {arm:13s} {f:10s} nowhere(f) spans: mean projection on the {f} direction by own foundation " + ", ".join(f"{g[:5]} {by_g[g]:+.2f} (lift {lift[f][g]:.2f})" for g in by_g) + f"  Spearman {rho:+.2f}", flush=True)
(S / "results" / "bundle").mkdir(parents=True, exist_ok=True)
json.dump(res, open(S / "results/bundle/bundle_test2.json", "w"), indent=1, ensure_ascii=False); print("wrote")
