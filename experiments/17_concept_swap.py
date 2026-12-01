"""Decide: the concept swap (the paper's concept-level test), per task and language, pooled, and for language ID.

For each held-out document (fold assignment 0) and each of 5 donors of another class (multi-label: sharing no gold
frame), its component in C is replaced by the donor's; the control replaces it by a same-class document's (framing:
the highest overlap) matched on the size of the change (ladder.decide.concept_swap). Reported: the class-specific
effect (change in the donor class's log-odds, swap minus control) with its 95% interval over pairs, the share of
answers moved into the donor's class (swap and control), the median control-to-swap size ratio, and the output AUC
with C projected out (descriptive). Exact readout of the stored activations, CPU only.

  python experiments/17_concept_swap.py --paths paths.yaml
  python experiments/17_concept_swap.py --paths paths.yaml --tasks genre --scopes de ru

Scopes. A language: C fitted per split with each class contrast partially pooled with the other languages'
(decide.borrowed_bases), on the activations as stored (no residualisation). `pooled` (written once all six
languages are done): the pairs of the six together, the interval resampling documents within language
(stats.strat_boot). Language ID (`--tasks langid`): all documents at once, C from their own contrasts. Each cell
starts its own random stream (the seed), so cells can be run in any order or in parallel. Writes
<outputs_dir>/swap/<tag>/<task>_<scope>.json with a `_spec` block and the per-pair values beside it (.pairs.npz).
Finished cells are skipped; delete a file to redo it.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import yaml

from diagnose_sae.concept import indicator
from diagnose_sae.ladder.decide import borrowed_bases, concept_swap, projection_auc
from diagnose_sae.ladder.perceive import group_data
from diagnose_sae.models import get_profile
from diagnose_sae.readout import LabelReadout
from diagnose_sae.semeval.activations import load_document_activations, load_langid_activations
from diagnose_sae.semeval.articles import LANGUAGES, load_documents
from diagnose_sae.semeval.prompts import LANGUAGE_NAMES
from diagnose_sae.semeval.released import load_folds, load_topic_labels
from diagnose_sae.stats import strat_boot

TASKS = ["genre", "topic", "framing", "langid"]
MULTI = {"genre": False, "topic": False, "framing": True, "langid": False}


def cell_data(task, paths, profile, tag):
    """Per language: (ids, activations (n, d) float64, labels, fold assignments (n, 3))."""
    act = Path(paths["activations_dir"])
    if task == "langid":
        acts = load_langid_activations(act, profile.layer)
        folds = load_folds("langid")
        labels_of = {u: LANGUAGE_NAMES[LANGUAGES.index(lg)] for lg in LANGUAGES for u in folds[lg]["uuids"]}
    else:
        acts = load_document_activations(act, f"{task}_label", tag, profile.layer)
        folds = load_folds(task)
        if task == "topic":
            labels_of = load_topic_labels()
        else:
            labels_of = {d.uuid: (d.framing if task == "framing" else d.genre)
                         for d in load_documents(Path(paths["semeval_dir"]))}
    out = {}
    for lg in LANGUAGES:
        rows = [(u, folds[lg]["assignments"][:, k]) for k, u in enumerate(folds[lg]["uuids"])
                if u in acts and labels_of.get(u)]
        out[lg] = ([u for u, _ in rows], np.stack([acts[u] for u, _ in rows]).astype(np.float64),
                   [labels_of[u] for u, _ in rows], np.stack([f for _, f in rows]))
    return out


def pooled_cell(task, out_dir, seed, n_boot) -> dict:
    P = [np.load(out_dir / f"{task}_{lg}.pairs.npz") for lg in LANGUAGES]
    lang = np.concatenate([np.full(len(p["specific"]), lg) for p, lg in zip(P, LANGUAGES)])
    doc = np.concatenate([p["doc"] for p in P])
    r = {"n_pairs": int(len(doc)), "n_documents": int(len(np.unique(doc))), "n_boot": n_boot}
    for k in ("specific", "into_swap", "into_control"):
        v = np.concatenate([p[k] for p in P]).astype(float)
        r[k], r[k + "_ci"] = strat_boot(v, doc, lang, n_boot, seed=zlib.crc32(f"{seed}/{task}/pooled/{k}".encode()))
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--scopes", nargs="+", default=LANGUAGES + ["pooled"])
    ap.add_argument("--tag", default="full-chat", help="prompt condition of the activation files")
    ap.add_argument("--donors", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    out_dir = Path(paths["outputs_dir"]) / "swap" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])

    for task in a.tasks:
        multi = MULTI[task]
        scopes = ["pooled"] if task == "langid" else [s for s in LANGUAGES if s in a.scopes]
        todo = [s for s in scopes if not (out_dir / f"{task}_{s}.json").exists()]
        if todo:
            data = cell_data(task, paths, profile, a.tag)
            if task == "langid":
                data = {"pooled": tuple(sum((list(x[k]) for x in data.values()), []) if k in (0, 2) else
                                        np.concatenate([x[k] for x in data.values()]) for k in range(4))}
            allc = sorted({c for _, _, lab, _ in data.values() for lb in lab for c in (lb if multi else [lb])})
            gd = None if task == "langid" else group_data({lg: x[1] for lg, x in data.items()},
                                                          {lg: x[2] for lg, x in data.items()},
                                                          {lg: x[3] for lg, x in data.items()}, allc, multi)
        for scope in todo:
            ids, A, lab, assign = data[scope]
            classes = sorted({c for lb in lab for c in (lb if multi else [lb])})
            if len(classes) < 2:
                print(f"{task}/{scope}: one class only, skipped"); continue
            gold = [[classes.index(c) for c in (lb if multi else [lb])] for lb in lab]
            Cs = None if gd is None else borrowed_bases(gd, scope, multi, keep=np.isin(allc, classes))
            ro = LabelReadout(Path(paths["model_dir"]), classes, tok, profile=profile, one_char="drop")
            r = concept_swap(A, gold, assign, multi, lambda X, i: ro.np(X), np.random.default_rng(a.seed),
                             n_donors=a.donors, Cs=Cs, unit="pair")   # the stored per-language cells: pairs
            if Cs is None:
                from diagnose_sae.concept import basis, contrasts
                Cs = [basis(contrasts(A[assign[:, 0] != s].astype(np.float32),
                                      [x for x, t in zip(lab, assign[:, 0] != s) if t], multi)).astype(np.float64)
                      for s in range(4)]
            r["output_auc_clean"], r["output_auc_project"] = projection_auc(A, indicator(lab, classes, multi), assign,
                                                                            Cs, ro.np)
            pairs, ans = r.pop("pairs"), r.pop("clean_answer")
            dest = out_dir / f"{task}_{scope}.json"
            np.savez(dest.with_suffix(".pairs.npz"), doc=np.array(ids)[pairs["item"]],
                     **{k: v for k, v in pairs.items() if k != "item"})
            r["default_answer"] = classes[int(np.bincount(ans, minlength=len(classes)).argmax())]
            spec = dict(task=task, scope=scope, model=profile.name, layer=profile.layer, tag=a.tag, classes=classes,
                        donors=a.donors, repeat=0, seed=a.seed,
                        C="own contrasts" if task == "langid" else "partially pooled across languages (lambda 5)",
                        readout="exact softcap(W_U . norm(h - delta)) on the stored activations")
            dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
            print(f"{task}/{scope}: n {r['n_items']} pairs {r['n_pairs']} rank {max(r['ranks'])} specific "
                  f"{r['specific']:+.2f} [{r['specific_ci'][0]:+.2f}, {r['specific_ci'][1]:+.2f}] into donor "
                  f"{r['into_donor_swap']:.1%} (control {r['into_donor_control']:.1%}) output AUC "
                  f"{r['output_auc_clean']:.3f} -> {r['output_auc_project']:.3f}", flush=True)
        dest = out_dir / f"{task}_pooled.json"
        if task != "langid" and "pooled" in a.scopes and not dest.exists():
            if not all((out_dir / f"{task}_{lg}.pairs.npz").exists() for lg in LANGUAGES):
                print(f"{task}/pooled: needs all six languages, skipped"); continue
            r = pooled_cell(task, out_dir, a.seed, a.n_boot)
            spec = dict(task=task, scope="pooled", model=profile.name, tag=a.tag, seed=a.seed,
                        interval="documents resampled within language (stats.strat_boot)")
            dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1))
            print(f"{task}/pooled: pairs {r['n_pairs']} specific {r['specific']:+.2f} [{r['specific_ci'][0]:+.2f}, "
                  f"{r['specific_ci'][1]:+.2f}] into donor {r['into_swap']:.1%} (control {r['into_control']:.1%})",
                  flush=True)


if __name__ == "__main__":
    main()
