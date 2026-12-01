"""The label-count control for framing: the ladder table's framing cells with the number of gold frames regressed
out of the activations.

A framing label's documents carry more frames than the rest, so every one-vs-rest contrast shares a "more frames"
direction, and such a direction replicates across folds too. Here the count is removed with language and log length
before C is fitted; stability, tau and the gate are then read as in experiments/10_ladder_table.py (Q_E, matched
token null, permutation null). 2,000 permutations per cell.

  python experiments/15_label_count.py --paths paths.yaml
  python experiments/15_label_count.py --paths paths.yaml --scopes pooled de --n-perm 200

Needs what experiments/10_ladder_table.py needs. Writes <outputs_dir>/label_count/<tag>/framing_<scope>.json with a
`_spec` block and the raw null draws beside it (.nulls.npz). Finished cells are skipped; delete a file to redo it.

Scopes as in experiments/10_ladder_table.py: pooled (language, log length and count regressed out, labels permuted
within language), or a language (log length and count within the language, contrasts partially pooled).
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
from diagnose_sae.readout import label_token_groups
from diagnose_sae.sae import load_unembedding
from diagnose_sae.semeval.activations import load_document_activations
from diagnose_sae.semeval.articles import LANGUAGES, load_documents, token_frame
from diagnose_sae.semeval.released import load_folds

TASK, TEMPLATE = "framing", "framing_label"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--scopes", nargs="+", default=["pooled"] + LANGUAGES)
    ap.add_argument("--tag", default="full-chat", help="prompt condition of the activation files")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-token-null", type=int, default=500)
    ap.add_argument("--n-gate-null", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    out_dir = Path(paths["outputs_dir"]) / "label_count" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in a.scopes if not (out_dir / f"{TASK}_{s}.json").exists()]
    if not todo:
        print("all cells done, skipped"); return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    E = load_unembedding(paths["model_dir"], profile)[0].numpy()
    frame_ids, counts = token_frame(Path(paths["semeval_dir"]), tok, Path(paths["outputs_dir"]) / "token_frame.json")
    med = float(np.median(list(counts.values())))
    labels_of = {d.uuid: d.framing for d in load_documents(Path(paths["semeval_dir"]))}
    folds = load_folds(TASK)
    acts = load_document_activations(Path(paths["activations_dir"]), TEMPLATE, a.tag, profile.layer)
    rows = [(u, lg, folds[lg]["assignments"][:, k]) for lg in LANGUAGES
            for k, u in enumerate(folds[lg]["uuids"]) if u in acts and u in labels_of]
    missing = sum(len(folds[lg]["uuids"]) for lg in LANGUAGES) - len(rows)
    A0 = np.stack([acts[u] for u, _, _ in rows]).astype(np.float64)
    labels = [labels_of[u] for u, _, _ in rows]
    lang = np.array([lg for _, lg, _ in rows]); assign = np.stack([f for _, _, f in rows])
    cov = [np.log([counts.get(u, med) for u, _, _ in rows]), np.array([len(lb) for lb in labels], dtype=float)]
    all_classes = sorted({c for lb in labels for c in lb})
    data = None
    for scope in todo:
        dest = out_dir / f"{TASK}_{scope}.json"
        m = np.ones(len(rows), bool) if scope == "pooled" else lang == scope
        lab = [lb for lb, k in zip(labels, m) if k]
        classes = sorted({c for lb in lab for c in lb})
        groups = label_token_groups(classes, tok, one_char="drop")  # the paper's rule
        Q, sizes = readout_subspace_E(E, groups), [len(g) for g in groups]
        rng = np.random.default_rng([a.seed, zlib.crc32(f"labelcount/{TASK}/{scope}".encode())])
        kw = dict(n_gate_null=a.n_gate_null, n_token_null=a.n_token_null, n_perm=a.n_perm, group_sizes=sizes,
                  return_nulls=True)
        if scope == "pooled":
            A = residualise(A0, groups=lang, covariates=cov)
            r = ladder(A, lab, assign, True, Q, E, frame_ids, lang, rng, **kw)
        else:
            if data is None:
                ms = {lg: lang == lg for lg in LANGUAGES}
                data = group_data({lg: residualise(A0[k], covariates=[c[k] for c in cov]) for lg, k in ms.items()},
                                  {lg: [lb for lb, t in zip(labels, k) if t] for lg, k in ms.items()},
                                  {lg: assign[k] for lg, k in ms.items()}, all_classes, True)
            rng_o = np.random.default_rng([a.seed, zlib.crc32(f"borrow/labelcount/{TASK}/{scope}".encode())])
            r = ladder_borrowed(data, scope, lab, all_classes, True, Q, E, frame_ids, rng, rng_o, **kw)
        np.savez(dest.with_suffix(".nulls.npz"), **r.pop("nulls"))
        spec = dict(task=TASK, scope=scope, model=profile.name, layer=profile.layer, tag=a.tag, template=TEMPLATE,
                    classes=classes, token_groups={c: [tok.decode([i]) for i in g] for c, g in zip(classes, groups)},
                    basis="Q_E: readout class rows; token null in groups of the same sizes",
                    covariates=(["language"] if scope == "pooled" else []) + ["log length", "number of gold frames"],
                    n_perm=a.n_perm, n_token_null=a.n_token_null, n_gate_null=a.n_gate_null, seed=a.seed,
                    fold_documents_without_activation_or_label=int(missing),
                    pass_rule="token and permutation percentile both > 99; delivered_interval reads the 95% "
                              "interval of the permutation p-value against 0.01")
        dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
        print(f"{TASK}/{scope}: n {r['n']} rank(Q) {r['r_q']} stability {r['fold_affinity']:.4f} "
              f"(pct {r['affinity_pctile']:.1f}) concept AUC {r['concept_auc']:.3f} gate pct {r['gate_pctile']:.1f} "
              f"tau {r['tau']:.4f} token pct {r['token_pctile']:.1f} perm pct {r['perm_pctile']:.2f} -> "
              f"{'delivered' if r['delivered'] else 'not delivered'} [{r['delivered_interval']}]", flush=True)


if __name__ == "__main__":
    main()
