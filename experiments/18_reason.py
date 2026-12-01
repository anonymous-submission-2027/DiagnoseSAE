"""Reason: which SAE features carry the concept into the answer (the paper's completeness, feature ablation
and logit-lens rows), per task and language, pooled, and for language ID.

Per cell, three steps, each written to its own file:
  completeness  feature orders fitted on the training part of each split of fold assignment 0 (writer, class-
                conditional attribution, compose, a random set matched to attribution's activation frequency, and a
                probe order if --probe-orders gives one), patched from the concept swap's donors on held-out
                documents: the share of the swap's class-specific effect recovered at k = 1..50, raw and projected
                onto C, and the reconstruction ceiling (ladder.reason.completeness; 5 donors, C as in
                experiments/17_concept_swap.py). With the logit lens of each order's consensus top 12.
  ablation      each order's top k ablated to its mean, cumulatively (or one at a time, --independent), against
                activation-matched decoys: the excess (decoy change minus real change in the gold log-odds) at k
                (ladder.reason.ablation_excess; E[z] over every document of the language's activation files).
  pooled        the excess at k of the six languages' documents together, the interval resampling documents within
                language (stats.strat_boot): the rung's criterion.

  python experiments/18_reason.py --paths paths.yaml
  python experiments/18_reason.py --paths paths.yaml --tasks genre --scopes de ru --k 12

Needs what experiments/17_concept_swap.py needs and the SAE (`sae` in paths.yaml; the paper's gate,
sae.load_sae), which encodes the stored activations on the CPU. Probe orders: a JSON {"<task>/<scope>": [order of
split 0, .., split 3]}; the default is the paper's (L1 probes on the latents, data/probe_orders/fold_probes.json).
The lens: `tokens`, the top tokens of the decoder row through the final norm's weight; `promotes`, the plain decoder
lens (no weight) with its scores, and `label_rank`, where it puts each task's label tokens (sae.label_rank). Writes
<outputs_dir>/reason/<tag>/<task>_<scope>.<step>.json (`_spec` + result; per-document excess in .npz).
Finished files are skipped; delete one to redo it.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch
import yaml

from diagnose_sae.ladder.decide import borrowed_bases
from diagnose_sae.ladder.perceive import group_data
from diagnose_sae.ladder.reason import BoundReadout, ablation_excess, completeness, consensus
from diagnose_sae.models import get_profile
from diagnose_sae.readout import LabelReadout, label_token_groups
from diagnose_sae.sae import decoder_matrix, encode, label_rank, lens_scores, load_sae, load_unembedding, logit_lens
from diagnose_sae.semeval.activations import load_document_activations, load_langid_activations
from diagnose_sae.semeval.articles import LANGUAGES, load_documents
from diagnose_sae.semeval.prompts import LANGUAGE_NAMES
from diagnose_sae.semeval.released import DATA_DIR, load_folds, load_label_words, load_topic_labels
from diagnose_sae.stats import strat_boot

TASKS = ["genre", "topic", "framing", "langid"]
MULTI = {"genre": False, "topic": False, "framing": True, "langid": False}


def cell_data(task, paths, profile, tag):
    """Per language: (ids, activations (n, d) float64, labels, fold assignments (n, 3)), and every activation row of
    the language's files (E[z] for the ablation: train + dev, topic also test)."""
    act = Path(paths["activations_dir"])
    if task == "langid":
        acts = load_langid_activations(act, profile.layer)
        folds = load_folds("langid")
        labels_of = {u: LANGUAGE_NAMES[LANGUAGES.index(lg)] for lg in LANGUAGES for u in folds[lg]["uuids"]}
    else:
        acts = load_document_activations(act, f"{task}_label", tag, profile.layer)
        folds = load_folds(task)
        labels_of = load_topic_labels() if task == "topic" else {
            d.uuid: (d.framing if task == "framing" else d.genre) for d in load_documents(Path(paths["semeval_dir"]))}
    out, rows_all = {}, {}
    for lg in LANGUAGES:
        rows = [(u, folds[lg]["assignments"][:, k]) for k, u in enumerate(folds[lg]["uuids"])
                if u in acts and labels_of.get(u)]
        out[lg] = ([u for u, _ in rows], np.stack([acts[u] for u, _ in rows]).astype(np.float64),
                   [labels_of[u] for u, _ in rows], np.stack([f for _, f in rows]))
        if task != "langid":
            sp = ("train", "dev", "test") if task == "topic" else ("train", "dev")
            rows_all[lg] = np.stack(list(load_document_activations(act, f"{task}_label", tag, profile.layer, (lg,),
                                                                   sp).values()))
    return out, rows_all


def write(dest: Path, spec: dict, r: dict) -> None:
    dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False,
                               default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--scopes", nargs="+", default=LANGUAGES + ["pooled"])
    ap.add_argument("--tag", default="full-chat", help="prompt condition of the activation files")
    ap.add_argument("--steps", nargs="+", default=["completeness", "ablation", "pooled"],
                    choices=["completeness", "ablation", "pooled"])
    ap.add_argument("--k", nargs="+", type=int, default=[12, 25], help="ablation depths")
    ap.add_argument("--independent", action="store_true", help="ablate one feature at a time")
    ap.add_argument("--k-orders", type=int, default=50, help="length of the fitted orders and completeness curves")
    ap.add_argument("--probe-orders", type=Path, default=DATA_DIR / "probe_orders/fold_probes.json")
    ap.add_argument("--donors", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    out_dir = Path(paths["outputs_dir"]) / "reason" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = "independent" if a.independent else "cumulative"
    abl = lambda task, s, k: out_dir / (f"{task}_{s}.ablation_k{k}" + ("_independent" if a.independent else ""))
    probes = json.loads(a.probe_orders.read_text()) if a.probe_orders else {}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    sae = W_dec = None
    E, w = load_unembedding(paths["model_dir"], profile)
    words = load_label_words()
    tables = {t: dict(zip(c, label_token_groups(c, tok, one_char="drop"))) for t, c in
              [(t, [x["label"] for x in words[t]]) for t in ("genre", "topic", "framing")] +
              [("persuasion", [x["label"] for x in words["persuasion"]["techniques"]])]}

    for task in a.tasks:
        multi = MULTI[task]
        scopes = ["pooled"] if task == "langid" else [s for s in LANGUAGES if s in a.scopes]
        todo = [s for s in scopes
                if ("completeness" in a.steps and not (out_dir / f"{task}_{s}.completeness.json").exists())
                or ("ablation" in a.steps and any(not Path(f"{abl(task, s, k)}.json").exists() for k in a.k))]
        if todo:
            if sae is None:
                sae = load_sae(paths["sae"]); W_dec, b_dec = decoder_matrix(sae)
            data, rows_all = cell_data(task, paths, profile, a.tag)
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
            gold = [[classes.index(c) for c in (lb if multi else [lb])] for lb in lab]
            Z = encode(sae, A)
            ro = BoundReadout(LabelReadout(Path(paths["model_dir"]), classes, tok, profile=profile, one_char="drop"))
            spec = dict(task=task, scope=scope, model=profile.name, layer=profile.layer, tag=a.tag,
                        sae=str(paths["sae"]), classes=classes, repeat=0, donors=a.donors, seed=a.seed,
                        k_orders=a.k_orders,
                        C="own contrasts" if task == "langid" else "partially pooled across languages (lambda 5)",
                        probe_orders=str(a.probe_orders) if f"{task}/{scope}" in probes else None)
            dest = out_dir / f"{task}_{scope}.completeness.json"
            if "completeness" in a.steps and not dest.exists():
                Cs = None if gd is None else borrowed_bases(gd, scope, multi, keep=np.isin(allc, classes))
                r = completeness(A, Z, W_dec, b_dec, gold, assign, multi, ro, np.random.default_rng(a.seed),
                                 K=a.k_orders, n_donors=a.donors, probe=probes.get(f"{task}/{scope}"), Cs=Cs)
                r["lens"] = {}
                for m, fo in r["fold_orders"].items():
                    top, cnt = consensus(fo, 12)
                    S = lens_scores(W_dec[top], E)
                    r["lens"][m] = [dict(feature=int(f), folds=int(cnt[f]), tokens=t,
                                         promotes=[[tok.decode([i]), round(float(s[i]), 3)]
                                                   for i in torch.topk(s, 16).indices.tolist()],
                                         label_rank={tt: label_rank(s, tb) for tt, tb in tables.items()})
                                    for f, t, s in zip(top, logit_lens(W_dec[top], E, w, tok, 8), S)]
                write(dest, spec, r)
                c = r["completeness"]
                print(f"{task}/{scope}: n {r['n']} pairs {r['n_pairs']} concept {r['concept_specific']:+.2f} "
                      f"SAE part {r['dict_part_rel']:.2f} error part {r['err_part_rel']:.2f} | k=12/25 "
                      + " ".join(f"{m} {c[m][11]:.2f}/{c[m][24]:.2f}" for m in c if not m.endswith("_C")),
                      flush=True)
            if "ablation" in a.steps and dest.exists():
                fo = json.loads(dest.read_text())["result"]["fold_orders"]
                zm = np.asarray((Z if task == "langid" else encode(sae, rows_all[scope])).mean(0)).ravel()
                for k in a.k:
                    d = Path(f"{abl(task, scope, k)}.json")
                    if d.exists():
                        continue
                    r = ablation_excess(A, Z, W_dec, gold, assign[:, 0], fo, ro, K=k, z_mean=zm,
                                        independent=a.independent)
                    np.savez(d.with_suffix(".npz"), **{f"{m}__{x}": (np.array(ids)[v["items"]["item"]] if x == "item"
                                                                      else v["items"][x]) for m, v in r.items()
                                                        for x in ("item", "excess_k")})
                    for v in r.values():
                        v.pop("items")
                    write(d, {**spec, "k": k, "ablation": mode}, r)
                    print(f"{task}/{scope} k={k} {mode}: " + " ".join(
                        f"{m} {v['excess']:+.2f} [{v['excess_ci'][0]:+.2f}, {v['excess_ci'][1]:+.2f}]"
                        for m, v in r.items()), flush=True)
        if "pooled" not in a.steps or task == "langid" or "pooled" not in a.scopes:
            continue
        for k in a.k:
            d = Path(f"{abl(task, 'pooled', k)}.json")
            parts = [Path(f"{abl(task, lg, k)}.npz") for lg in LANGUAGES]
            if d.exists() or not all(p.exists() for p in parts):
                continue
            Pz = [np.load(p) for p in parts]
            r = {}
            for m in sorted({x.split("__")[0] for x in Pz[0].files}):
                v = [p[f"{m}__excess_k"][:, k - 1] for p in Pz]
                lang = np.concatenate([np.full(len(x), lg) for x, lg in zip(v, LANGUAGES)])
                x = np.concatenate(v)
                mean, ci = strat_boot(x, None, lang, a.n_boot, seed=zlib.crc32(f"{a.seed}/{task}/{m}/{k}".encode()))
                r[m] = dict(excess=mean, ci=ci, n_documents=int(len(x)),
                            per_language_mean={lg: float(y.mean()) for lg, y in zip(LANGUAGES, v)})
            write(d, dict(task=task, scope="pooled", k=k, ablation=mode, n_boot=a.n_boot, seed=a.seed,
                          interval="documents resampled within language"), r)
            print(f"{task}/pooled k={k} {mode}: " + " ".join(
                f"{m} {v['excess']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" for m, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
