"""Perceive and deliver for the document tasks (the paper's ladder table, document rows).

For every task and scope (the six languages pooled, and each language): concept stability with its
permutation null, concept AUC, the readout gate, and transmission tau on the readout's own token
rows (Q_E) with the matched token null and the permutation null. 2,000 permutations per cell.

  python experiments/10_ladder_table.py --paths paths.yaml
  python experiments/10_ladder_table.py --paths paths.yaml --tasks genre --scopes pooled de --n-perm 200

Needs the SemEval-2023 Task 3 release, the model's weights and tokenizer (CPU only: the unembedding
and the tokenizer are read, the model is not run) and the read-position activations
(diagnose_sae.semeval.activations). Writes <outputs_dir>/ladder/<tag>/<task>_<scope>.json with a
`_spec` block, and the raw null draws beside it (.nulls.npz), so a different verdict rule can be
read off without a rerun. Finished cells are skipped; delete a file to redo it.

Scopes. Pooled: activations residualised for language and log length, labels permuted within
language. A language: residualised for log length within the language; class contrasts partially
pooled with the other languages (ladder.deliver.ladder_borrowed).
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import yaml

from diagnose_sae.folds import residualise
from diagnose_sae.ladder.deliver import ladder, ladder_borrowed, readout_subspace_E
from diagnose_sae.ladder.perceive import group_data
from diagnose_sae.models import get_profile
from diagnose_sae.readout import label_token_groups, pooled_token_groups
from diagnose_sae.sae import load_unembedding
from diagnose_sae.semeval.activations import load_document_activations
from diagnose_sae.semeval.articles import LANGUAGES, load_documents, token_frame
from diagnose_sae.semeval.hierarchy import PARENT
from diagnose_sae.semeval.released import load_folds, load_topic_labels

# template read for each task (the paper's main cells), and whether an item carries several labels
TEMPLATE = {"genre": "genre_label", "topic": "topic_label", "framing": "framing_label",
            "persuasion": "persuasion_decl", "persuasion_parents": "persuasion_decl"}
MULTI = {"genre": False, "topic": False, "framing": True, "persuasion": True, "persuasion_parents": True}


def task_labels(task: str, docs: dict, topic: dict) -> dict:
    if task == "topic":
        return topic
    get = {"genre": lambda d: d.genre, "framing": lambda d: d.framing, "persuasion": lambda d: d.persuasion,
           "persuasion_parents": lambda d: d.persuasion_parents}[task]
    return {u: get(d) for u, d in docs.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--tasks", nargs="+", default=list(TEMPLATE), choices=list(TEMPLATE))
    ap.add_argument("--scopes", nargs="+", default=["pooled"] + LANGUAGES)
    ap.add_argument("--tag", default="full-chat", help="prompt condition of the activation files")
    ap.add_argument("--template", action="append", default=[], metavar="TASK=ID",
                    help="read another template for a task, e.g. persuasion=persuasion_q")
    ap.add_argument("--one-char", choices=["drop", "listed"], default="drop",
                    help="one-character first tokens in the readout's token groups (readout.label_token_groups)")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-token-null", type=int, default=500)
    ap.add_argument("--n-gate-null", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    template = {**TEMPLATE, **dict(t.split("=", 1) for t in a.template)}
    out_dir = Path(paths["outputs_dir"]) / "ladder" / (a.tag + ("" if a.one_char == "drop" else "-onechar-listed"))
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    E = load_unembedding(paths["model_dir"], profile)[0].numpy()
    frame_ids, counts = token_frame(Path(paths["semeval_dir"]), tok, Path(paths["outputs_dir"]) / "token_frame.json")
    med = float(np.median(list(counts.values())))
    docs = {d.uuid: d for d in load_documents(Path(paths["semeval_dir"]))}
    topic = load_topic_labels()

    for task in a.tasks:
        multi = MULTI[task]
        folds = load_folds("topic" if task == "topic" else "gold")
        acts = load_document_activations(Path(paths["activations_dir"]), template[task], a.tag, profile.layer)
        labels_of = task_labels(task, docs, topic)
        rows = [(u, lang, folds[lang]["assignments"][:, k]) for lang in LANGUAGES
                for k, u in enumerate(folds[lang]["uuids"]) if u in acts and u in labels_of]
        missing = sum(len(folds[lang]["uuids"]) for lang in LANGUAGES) - len(rows)
        A0 = np.stack([acts[u] for u, _, _ in rows]).astype(np.float64)
        labels = [labels_of[u] for u, _, _ in rows]
        lang = np.array([lg for _, lg, _ in rows]); assign = np.stack([f for _, _, f in rows])
        loglen = np.log([counts.get(u, med) for u, _, _ in rows])
        all_classes = sorted({c for lb in labels for c in lb} if multi else set(labels))
        data = None
        for scope in a.scopes:
            dest = out_dir / f"{task}_{scope}.json"
            if dest.exists():
                print(f"{task}/{scope}: done, skipped"); continue
            m = np.ones(len(rows), bool) if scope == "pooled" else lang == scope
            lab = [lb for lb, k in zip(labels, m) if k]
            classes = sorted({c for lb in lab for c in lb} if multi else set(lab))
            groups = (pooled_token_groups(PARENT, classes, tok, one_char=a.one_char) if task == "persuasion_parents"
                      else label_token_groups(classes, tok, a.one_char))
            Q, sizes = readout_subspace_E(E, groups), [len(g) for g in groups]
            rng = np.random.default_rng([a.seed, zlib.crc32(f"{task}/{scope}".encode())])
            kw = dict(n_gate_null=a.n_gate_null, n_token_null=a.n_token_null, n_perm=a.n_perm, group_sizes=sizes,
                      return_nulls=True)
            if scope == "pooled":
                r = ladder(residualise(A0, groups=lang, covariates=[loglen]), lab, assign, multi, Q, E, frame_ids,
                           lang, rng, **kw)
            else:
                if data is None:
                    ms = {lg: lang == lg for lg in LANGUAGES}
                    data = group_data({lg: residualise(A0[k], covariates=[loglen[k]]) for lg, k in ms.items()},
                                      {lg: [lb for lb, t in zip(labels, k) if t] for lg, k in ms.items()},
                                      {lg: assign[k] for lg, k in ms.items()}, all_classes, multi)
                rng_o = np.random.default_rng([a.seed, zlib.crc32(f"borrow/{task}/{scope}".encode())])
                r = ladder_borrowed(data, scope, lab, all_classes, multi, Q, E, frame_ids, rng, rng_o, **kw)
            nulls = r.pop("nulls")
            np.savez(dest.with_suffix(".nulls.npz"), **nulls)
            shown = {c: [tok.decode([i]) for i in g] for c, g in zip(classes, groups)}
            spec = dict(task=task, scope=scope, model=profile.name, layer=profile.layer, tag=a.tag,
                        template=template[task], classes=classes, token_groups=shown,
                        one_char=a.one_char, basis="Q_E: readout class rows; token null in groups of the same sizes",
                        n_perm=a.n_perm, n_token_null=a.n_token_null, n_gate_null=a.n_gate_null, seed=a.seed,
                        fold_documents_without_activation_or_label=int(missing),
                        pass_rule="token and permutation percentile both > 99; delivered_interval reads the "
                                  "95% interval of the permutation p-value against 0.01")
            dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
            print(f"{task}/{scope}: n {r['n']} rank(Q) {r['r_q']} stability {r['fold_affinity']:.3f} "
                  f"(pct {r['affinity_pctile']:.1f}) concept AUC {r['concept_auc']:.3f} "
                  f"gate pct {r['gate_pctile']:.1f} tau {r['tau']:.4f} token pct {r['token_pctile']:.1f} "
                  f"perm pct {r['perm_pctile']:.2f} -> {'delivered' if r['delivered'] else 'not delivered'} "
                  f"[{r['delivered_interval']}]", flush=True)

if __name__ == "__main__":
    main()
