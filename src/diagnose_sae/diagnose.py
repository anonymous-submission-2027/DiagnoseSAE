"""Interface to call the diagnosis: diagnose(activations, labels, ...).

The ladder (the paper, Section 3), on activations read at the answer position of a prompt
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .folds import iter_folds, make_folds, residualise
from .ladder.decide import balanced_accuracy, bootstrap_bacc, bootstrap_gain, concept_swap, fit_offsets_coordinate
from .ladder.deliver import ladder, readout_subspace, readout_subspace_E
from .ladder.perceive import permute_within
from .stats import auc

COVERAGE_MIN = 0.6  # token coverage for label names


@dataclass
class Diagnosis:
    classes: list[str]
    multi_label: bool
    n: int
    perceive_deliver: dict
    readout: str = ""
    deliver: dict | None = None
    decide: dict | None = None
    calibration: dict | None = None
    reason: dict | None = None
    logit_range: dict | None = None
    verdicts: dict = field(default_factory=dict)
    coverage: float | None = None

    def report(self) -> str:
        lines = [f"{self.n} items, {len(self.classes)} classes"
                 f"{' (multi-label)' if self.multi_label else ''}; readout: {self.readout}"]
        low = self.coverage is not None and self.coverage < COVERAGE_MIN
        lines.append("coverage   not recorded" if self.coverage is None else
                     f"coverage   readout coverage {self.coverage:.3f} (top-1 token in a label group)"
                     + (f" [cov<{COVERAGE_MIN:g}]: the model often answers outside the label groups; read every "
                        "rung with care" if low else ""))
        pdl = self.perceive_deliver
        auc = pdl.get('concept_auc')
        auc_s = (f"{auc:.3f}{' (within groups)' if pdl.get('concept_auc_within_groups') else ''}" if auc is not None
                 else "n/a (too few items per group and class)")
        lines.append(f"perceive   fold affinity {pdl['fold_affinity']:.3f}, percentile {pdl['affinity_pctile']:.1f} "
                     f"among permuted-label fits (p99 {pdl['perm_affinity_p99']:.3f}); concept AUC {auc_s}"
                     f" -> {self.verdicts['perceive']}")
        if self.deliver:
            t = self.deliver; st = t["specific_tau_null"]; eta = t["nulls"]["eta_share"]; o = t["observed"]
            resid = (" (other labels regressed out: " + ", ".join(t["residualised_on"]) + ")"
                     if t["residualised_on"] else "")
            lines.append(f"deliver    concept side: specific tau {t['specific_tau']:.4f}{resid}"
                         f", percentile {st['pctile']:.1f} (permutation null, {st['n']} draws, p99 {st['p99']:.4f})")
            lines.append(f"           score side: delivered amount eta {o['eta_share']:.3f} (mean squared change of the class scores "
                         f"from removing C, relative to their total variation; can exceed 1), "
                         f"percentile {eta['permutation']['pctile']:.1f} "
                         f"(permutation, p99 {eta['permutation']['p99']:.3f}) "
                         f"and {eta['covariance']['pctile']:.1f} (covariance, {eta['covariance']['n']} draws, p99 "
                         f"{eta['covariance']['p99']:.3f}); answers changed by removing C {100 * o['changed']:.1f}%, "
                         f"margin overturned {100 * o['overturned']:.1f}% -> {t['reading']} "
                         f"-> {self.verdicts['deliver']}")
            lines.append(f"           tau-only rule (submitted paper): tau {pdl['tau']:.4f}; percentile "
                         f"{pdl['token_pctile']:.1f} (token null), {pdl['perm_pctile']:.1f} (permutation null, "
                         f"{pdl['n_perm']} draws; interval reading {pdl['delivered_interval']}) -> "
                         f"{self.verdicts['deliver_tau_only']}")
        else:
            lines.append(f"deliver    tau {pdl['tau']:.4f}; percentile {pdl['token_pctile']:.1f} (token null), "
                         f"{pdl['perm_pctile']:.1f} (permutation null, {pdl['n_perm']} draws; interval reading "
                         f"{pdl['delivered_interval']}) -> {self.verdicts['deliver']} (tau-only rule of the "
                         f"submitted paper; two_sided=False)")
        if self.decide:
            d = self.decide
            unit = {"item": "documents", "pair": "(document, donor) pairs"}.get(d.get("ci_unit"), d.get("ci_unit"))
            lines.append(f"decide     swap effect {d['specific']:+.2f} [{d['specific_ci'][0]:+.2f}, "
                         f"{d['specific_ci'][1]:+.2f}] log-odds (interval over {unit}); answers moved into the "
                         f"donor's class {100 * d['into_donor_swap']:.1f}% vs {100 * d['into_donor_control']:.1f}% "
                         f"for the control -> {self.verdicts['decide']}")
        if self.calibration:
            c = self.calibration
            if "bacc_raw" in c:
                g = c["fit_gain"]; rg = c["bacc_fitted_range"]
                lines.append(f"calibrate  balanced accuracy {c['bacc_raw']:.3f} raw, {c['bacc_fitted']:.3f} "
                             f"with offsets fitted on training folds (mean of {len(c['bacc_by_repeat'])} fold "
                             f"repeats, range {rg[0]:.3f}-{rg[1]:.3f}); gain on repeat 0 {g['observed']:+.3f} "
                             f"[{g['gain_ci'][0]:+.3f}, {g['gain_ci'][1]:+.3f}]; shuffled-label "
                             f"fits: median {g['null_median']:+.3f}, percentile {g['pctile']:.1f}; most frequent "
                             f"answer {100 * c['modal_share_raw']:.0f}% of items -> {self.verdicts['calibrate']}")
            if "bacc_by_group" in c:
                lines.append("           per group (raw -> fitted): " + "; ".join(
                    f"{g} {r['bacc_raw']:.3f} -> {r['bacc_fitted']:.3f} (n {r['n']})"
                    for g, r in c["bacc_by_group"].items()))
            if "pmi" in c:
                p = c["pmi"]
                lines.append(f"           label-free correction (scores minus the content-free prior): balanced "
                             f"accuracy {p['bacc']:.3f} (raw {p['bacc_raw']:.3f}), precision at 1 {p['p_at_1']:.3f} "
                             f"(raw {p['p_at_1_raw']:.3f})")
            lines.append(f"           output AUC per class (mean) {c['output_auc_mean']:.3f}"
                         f"{' (within groups, pair-weighted)' if c.get('output_auc_within_groups') else ''}")
        if self.logit_range:
            r = self.logit_range
            cap = f"; soft-cap {r['softcap']:g}" if r["softcap"] else ""
            lines.append(f"logits     winning class's raw logit p5 / p50 / p95 {r['p5']:.1f} / {r['p50']:.1f} / "
                         f"{r['p95']:.1f}{cap}")
            if r["near_softcap"]:
                lines.append("           note: the median is within 10% of the soft-cap, where tanh compresses the "
                             "logits; effects in log-odds are smaller than the same change gives in the linear range")
        if self.reason:
            r = self.reason
            best = max(r["completeness"], key=lambda m: r["completeness"][m][r["k_report"] - 1])
            lines.append(f"reason     SAE part of the swap effect {r['dict_part_rel']:.2f}; best order "
                         f"'{best}' recovers {r['completeness'][best][r['k_report'] - 1]:.2f} with "
                         f"{r['k_report']} features")
        lines.append("")
        lines.append(self.verdicts.get("reading", ""))
        if low:  # the paper's marker on every verdict and on the reading
            lines = [ln + f" [cov<{COVERAGE_MIN:g}]" if "-> " in ln else ln for ln in lines[:-1]] + \
                    [lines[-1] + f" [cov<{COVERAGE_MIN:g}]"]
        return "\n".join(lines)


def _reading(v: dict, yesno: bool = False) -> str:
    if v["perceive"] == "not perceived":
        return ("The distinction is not stable in the activations at this position: the model "
                "does not represent it reliably. Changing the answer format will not help; try "
                "clearer label definitions, a different model, or a fine-tuned annotator.")
    if v["deliver"] == "not delivered":
        if v.get("deliver_reading") == "score-side only":
            return ("The model represents the distinction, and removing its component changes the label scores "
                    "more than the nulls do (score side), but the share of the "
                    "component lying in the directions the label words are read from is not above that of "
                    "shuffled labels (concept side, specific tau), so delivery is not shown on both sides. "
                    "Read the concept swap before trusting the answer, or read the distinction with a "
                    "probe on the activations.")
        if v.get("deliver_reading") == "concept-side only":
            return ("The model represents the distinction and its component lies along the directions the "
                    "label words are read from, but removing it does not move the label scores more than "
                    "the nulls do, so the answer barely expresses it. " + _ask(yesno))
        return ("The model represents the distinction but it does not reach the directions the "
                "label words are read from, so the answer cannot express it. " + _ask(yesno))
    if v.get("decide") == "not decided":
        return ("The distinction reaches the readout but swapping it does not change the answer: "
                "something else sets the decision. Inspect the answer's other inputs (label "
                "priors, prompt wording) before trusting the labels.")
    if v.get("calibrate") == "biased":
        return ("The distinction is represented, delivered and used, but the decision rule is "
                "biased: per-label offsets fitted on training folds raise held-out balanced "
                "accuracy by more than the same fit on shuffled labels does. Correct the answer "
                "with those offsets (or a calibration set) rather than by changing the prompt.")
    if "calibrate" not in v:  # multi-label: no calibration step was run
        return ("No failure found on the rungs run: the distinction is represented, reaches the answer "
                "and sets it; the decision rule was not tested (no calibration step for multi-label prompts).")
    return ("No failure found on this ladder: the distinction is represented, reaches the "
            "answer, sets it, and the decision rule is not measurably biased.")


def _ask(yesno: bool) -> str:
    if yesno:  # already one yes/no question per label
        return "Rephrase the question, or read the distinction with a probe on the activations."
    return ("Ask for it in a form the readout carries (for example one yes/no question per label), or read "
            "it with a probe on the activations.")




def _p_at_1(pred, gold) -> float:
    """Share of items whose top class is among their gold classes."""
    return float(np.mean([p in g for p, g in zip(pred, gold)]))


def diagnose(A: np.ndarray, labels: list, *, readout, E: np.ndarray, tok=None, classes: list[str] | None = None,
             Q: np.ndarray | None = None, label_words: dict | None = None, frame_ids: np.ndarray | None = None,
             groups=None, covariates=None, assign: np.ndarray | None = None, n_splits: int = 4,
             n_repeats: int = 3, yesno: bool | None = None, two_sided: bool = True, other_labels: dict | None = None,
             swap: bool = True, n_donors: int = 5, swap_unit: str = "item", calibration: bool = True,
             prior_scores=None, n_gate_null: int = 300, n_token_null: int = 500, n_perm: int = 2000,
             n_cov: int = 1000, n_gain_perm: int = 200, sae=None, Z=None, reason_k: int = 12,
             coverage: float | None = None, seed: int = 0) -> Diagnosis:
    """Run the ladder.

    A          (n, d) activations at the read position (last prompt token)
    labels     class name per item, or a list of class names per item (multi-label)
    readout    readout.LabelReadout for the classes (exact final-layer readout)
    E          (vocab, d) unembedding matrix, for the token null (sae.load_unembedding)
    tok        the model's tokenizer; needed only for label_words (or pass Q)
    classes    class order (default: sorted); must match the readout's classes
    Q          readout subspace. Default: Q_E, the rows of the readout's own token groups
               (readout.groups), with the token null drawn in groups of the same sizes. For a
               yes/no task, one direction (d, 1)
    label_words  {class: [surface names]}: build the name-based Q from these words instead
    frame_ids  vocabulary ids the token null draws from (default: every id); pass the ids of
               tokens occurring in your corpus
    groups     group per item (for example language): permutations stay within groups, and
               with `covariates` (for example log token count) are regressed out of A for
               perceive and deliver. With groups, the concept AUC and the output AUC are taken
               within groups and pair-weighted (stats.strat_auc), and the swap's interval
               resamples documents within groups
    assign     (n, n_repeats) fold assignment (default: folds.make_folds)
    yesno      read a binary task as one yes/no question (the paper's one-direction cell,
               ladder.deliver.ladder_yesno: q_E = the "yes" group's mean unembedding row minus the
               "no" group's, token null in two groups of the same sizes). None (default): when there
               are exactly two classes whose lower-cased names are a known pair
               (readout.YESNO_PAIRS: yes/no, ja/nein, oui/non, sí/no, true/false); the first name
               of the pair is "yes". True: force it (two classes; "yes" is the pair's first name, or
               classes[0] for other names). False: read the two classes as a rank-2 Q_E
    two_sided  the revised Deliver verdict (ladder.deliver.deliver_two_sided): specific tau and the
               delivered amount eta, each against its nulls; the tau-only verdict of the submitted
               paper is kept beside it (verdicts["deliver_tau_only"]). False: tau only
    other_labels  {name: label or list of labels per item}: other labelled variables whose gold is
               regressed out for specific tau (None: specific tau is the ladder's tau)
    swap_unit  the swap interval's resampling unit: 'item' (documents; the paper and
               docs/apply_to_your_task.md, Implementation notes) or 'pair' ((document, donor) pairs; this function's former default)
    prior_scores  (K,) or (n, K): the model's class scores on a content-free prompt (the class
               logits, readout.class_logits, of the activation read from prompts.prior_prompt, one
               forward pass per template). Adds the label-free correction (scores minus prior,
               argmax) under calibration["pmi"]
    sae, Z     optional: a JumpReLUSAE and the items' latents (CSR), for the reason rung
    n_perm     permutation draws for stability, tau and the two-sided verdict (2,000 as in the
               paper; a pass needs > 99th percentile, and the result carries the p-value's interval)
    n_cov      covariance-null draws for the delivered amount (1,000 as in the paper)
    n_gain_perm  shuffled-label refits for the calibration gain's null
    coverage   share of items whose top-1 next token lies in a label group (extract.coverage_check),
               reported first; below COVERAGE_MIN the report warns and marks the readings
    """
    import torch

    from .ladder.deliver import deliver_two_sided, ladder_yesno, readout_direction_E
    from .readout import yesno_pair
    from .stats import strat_auc
    if coverage is not None and coverage < COVERAGE_MIN:
        warnings.warn(f"readout coverage {coverage:.3f} < {COVERAGE_MIN}: the top-1 token is often outside the "
                      f"label groups; readings are marked [cov<{COVERAGE_MIN:g}]")
    rng = np.random.default_rng(seed)
    A = np.asarray(A, dtype=np.float64)
    multi = any(isinstance(y, (list, tuple, set)) for y in labels)
    classes = classes or sorted({c for y in labels for c in (y if multi else [y])})
    idx = {c: k for k, c in enumerate(classes)}
    gold = [sorted(idx[c] for c in y) if multi else [idx[y]] for y in labels]
    lab = [list(y) for y in labels] if multi else list(labels)
    K = len(classes)
    Ygold = np.array([[k in g for k in range(K)] for g in gold], dtype=float)
    if assign is None:
        assign = make_folds(lab, n_splits, n_repeats, seed)

    # which readout: one yes/no direction, or the classes' subspace
    yes_idx = None
    if yesno is None:
        yes_idx = None if multi else yesno_pair(classes)
    elif yesno:
        if multi or K != 2:
            raise ValueError("yesno=True needs a single-label task with exactly two classes")
        yes_idx = yesno_pair(classes)
        yes_idx = 0 if yes_idx is None else yes_idx
    is_yn = yes_idx is not None
    if is_yn and label_words is not None:
        raise ValueError("label_words is not used for a yes/no task: q_E is built from the readout's token groups")

    frame_ids = np.arange(len(E)) if frame_ids is None else np.asarray(frame_ids)
    grp = np.zeros(len(A), dtype=int) if groups is None else np.asarray(groups)
    A_r = residualise(A, groups, covariates) if (groups is not None or covariates is not None) else A

    if is_yn:
        no_idx = 1 - yes_idx
        yn_groups = [readout.groups[yes_idx], readout.groups[no_idx]]
        if Q is None:
            q = readout_direction_E(E, yn_groups)
        elif Q.ndim == 2 and Q.shape[1] == 1:
            q = Q[:, 0]
        else:
            raise ValueError("a yes/no task reads one direction: pass Q as (d, 1)")
        y01 = np.array([int(g[0] == yes_idx) for g in gold])
        pdl = ladder_yesno(A_r, y01, assign, q, E, frame_ids, grp, rng, [len(g) for g in yn_groups],
                           n_gate_null=n_gate_null, n_token_null=n_token_null, n_perm=n_perm)
        pdl["concept_auc_within_groups"] = groups is not None
        read = f"one yes/no direction q_E ('{classes[yes_idx]}' group minus '{classes[no_idx]}' group)"
        Q2, lab2 = q[:, None], y01
    else:
        sizes = None
        if Q is None and label_words is not None:
            if tok is None:
                raise ValueError("pass `tok` to build Q from `label_words`")
            Q = readout_subspace(E, tok, classes, words=label_words)
            read = "name-based Q (label_words)"
        elif Q is None:
            Q, sizes = readout_subspace_E(E, readout.groups), [len(g) for g in readout.groups]
            read = f"class subspace Q_E (rank {Q.shape[1]})"
        else:
            read = f"given Q (rank {Q.shape[1]})"
        pdl = ladder(A_r, lab, assign, multi, Q, E, frame_ids, grp, rng, n_gate_null=n_gate_null,
                     n_token_null=n_token_null, n_perm=n_perm, group_sizes=sizes,
                     auc_within_groups=groups is not None)
        pdl["concept_auc_within_groups"] = groups is not None
        Q2, lab2 = Q, lab
    tau_only = "delivered" if pdl["delivered"] else "not delivered"
    v = {"perceive": "perceived" if pdl["perceived"] else "not perceived", "deliver_tau_only": tau_only}
    out = Diagnosis(classes, multi, len(A), pdl, readout=read, verdicts=v, coverage=coverage)
    if two_sided:
        # its own stream, so the other rungs' draws do not depend on whether it runs
        t = deliver_two_sided(A_r, A, lab2, assign, multi, Q2, readout, grp, np.random.default_rng([seed, 2]),
                              yesno=is_yn, Y=Ygold, other_labels=other_labels, n_perm=n_perm, n_cov=n_cov,
                              n_splits=n_splits)
        out.deliver = t
        v["deliver"] = "delivered" if t["delivered"] else "not delivered"
        v["deliver_reading"] = t["reading"]
    else:
        v["deliver"] = tau_only

    if swap:
        d = concept_swap(A, gold, assign, multi, lambda X, i: readout.np(X), rng, n_donors=n_donors,
                         unit=swap_unit, strata=grp if (groups is not None and swap_unit == "item") else None)
        d = {k: val for k, val in d.items() if k not in ("clean_answer", "pairs")}
        out.decide = d
        # the class-specific log-odds effect decides; how many answers flip is secondary (a
        # biased decision rule can hold the argmax fixed while the concept moves the scores)
        v["decide"] = "decided" if d["specific_ci"][0] > 0 else "not decided"

    if calibration:
        S = readout.np(A)
        if groups is None:
            c = {"output_auc": {cl: auc(Ygold[:, k], S[:, k]) for k, cl in enumerate(classes)}}
        else:
            c = {"output_auc": {cl: strat_auc(Ygold[:, k], S[:, k], grp)[0] for k, cl in enumerate(classes)}}
        c["output_auc_within_groups"] = groups is not None
        c["output_auc_mean"] = float(np.nanmean([x for x in c["output_auc"].values() if x is not None]))
        raw = S.argmax(1)
        if not multi:
            y = np.array([g[0] for g in gold])
            # offsets fitted on the training part of every split of every fold repeat, scored held out
            reps = []
            for r in range(assign.shape[1]):
                p = np.empty(len(y), dtype=int)
                for tr, ho in iter_folds(assign[:, r:r + 1], n_splits):
                    p[ho] = (S[ho] + fit_offsets_coordinate(S[tr], y[tr], K)).argmax(1)
                reps.append(p)
            b = [balanced_accuracy(y, p, K) for p in reps]
            c.update(bacc_raw=balanced_accuracy(y, raw, K), bacc_fitted=float(np.mean(b)), bacc_by_repeat=b,
                     bacc_fitted_range=[min(b), max(b)], bacc_fitted_repeat0=b[0],
                     bacc_raw_ci=bootstrap_bacc(y, raw, K, rng), bacc_fitted_ci=bootstrap_bacc(y, reps[0], K, rng),
                     modal_share_raw=float(np.bincount(raw, minlength=K).max() / len(raw)))
            if groups is not None:
                # the same held-out predictions read per group (a genre, a source, a language)
                c["bacc_by_group"] = {}
                for gname in sorted(set(grp.tolist()), key=str):
                    m = grp == gname
                    c["bacc_by_group"][str(gname)] = dict(
                        n=int(m.sum()), gold_share=[float((y[m] == k).mean()) for k in range(K)],
                        bacc_raw=balanced_accuracy(y[m], raw[m], K),
                        bacc_fitted=float(np.mean([balanced_accuracy(y[m], p[m], K) for p in reps])),
                        bacc_fitted_repeat0=balanced_accuracy(y[m], reps[0][m], K),
                        answer_share_raw=[float((raw[m] == k).mean()) for k in range(K)],
                        answer_share_fitted=[float((reps[0][m] == k).mean()) for k in range(K)])
            # the gain and its null on repeat 0 (the paper's definition): the same cross-fit on
            # shuffled training labels, what fitting buys for nothing
            base, obs = c["bacc_raw"], b[0] - c["bacc_raw"]
            null = []
            for _ in range(n_gain_perm):
                p0 = np.empty(len(y), dtype=int)
                for tr, ho in iter_folds(assign[:, :1], n_splits):
                    yp = np.array(permute_within(list(y[tr]), grp[tr], rng))
                    p0[ho] = (S[ho] + fit_offsets_coordinate(S[tr], yp, K)).argmax(1)
                null.append(balanced_accuracy(y, p0, K) - base)
            null = np.array(null)
            pct = float(100 * (null < obs).mean())
            ci = bootstrap_gain(y, raw, reps[0], K, seed=seed)
            c["fit_gain"] = {"observed": float(obs), "repeat": 0, "gain_ci": ci, "n_perm": n_gain_perm,
                             "null_median": float(np.median(null)), "null_p99": float(np.quantile(null, 0.99)),
                             "pctile": pct}
            v["calibrate"] = "biased" if (ci[0] > 0 and pct > 99) else "not measurably biased"
        if prior_scores is not None:
            if not hasattr(readout, "class_logits"):
                raise ValueError("prior_scores needs a readout with class_logits (readout.LabelReadout)")
            with torch.no_grad():
                Zc = readout.class_logits(torch.as_tensor(A)).numpy()
            pr = np.asarray(prior_scores, dtype=float)
            if pr.shape not in ((K,), (len(A), K)):
                raise ValueError(f"prior_scores must have shape ({K},) or ({len(A)}, {K}), got {pr.shape}")
            pmi = (Zc - pr).argmax(1)
            yb = Ygold.astype(bool) if multi else np.array([g[0] for g in gold])
            c["pmi"] = {"bacc": balanced_accuracy(yb, pmi, K), "bacc_raw": balanced_accuracy(yb, raw, K),
                        "p_at_1": _p_at_1(pmi, gold), "p_at_1_raw": _p_at_1(raw, gold),
                        "modal_share": float(np.bincount(pmi, minlength=K).max() / len(pmi)),
                        "prior": pr.tolist() if pr.ndim == 1 else "per item"}
            if not multi:
                c["pmi"]["gain_ci"] = bootstrap_gain(yb, raw, pmi, K, seed=seed + 1)
        out.calibration = c

    if hasattr(readout, "class_logits"):
        with torch.no_grad():
            win = readout.class_logits(torch.as_tensor(A)).numpy().max(1)
        cap = getattr(getattr(readout, "profile", None), "softcap", None)
        p5, p50, p95 = (float(x) for x in np.percentile(win, [5, 50, 95]))
        out.logit_range = {"p5": p5, "p50": p50, "p95": p95, "softcap": cap,
                           "near_softcap": bool(cap is not None and p50 >= 0.9 * cap)}

    if sae is not None and Z is not None:
        from .ladder.reason import BoundReadout, completeness
        from .sae import decoder_matrix
        W_dec, b_dec = decoder_matrix(sae)
        r = completeness(A, Z, W_dec, b_dec, gold, assign, multi, BoundReadout(readout), rng,
                         K=max(reason_k, 12), n_donors=n_donors)
        r["k_report"] = reason_k
        out.reason = r

    v["reading"] = _reading(v, yesno=is_yn)
    return out
