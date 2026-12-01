"""Perceive and deliver for the document's language (the paper's language-identification rows: the instrument
control), read the same way as the tasks.

The concept is the article's language; the readout's classes are the six language names (semeval.prompts.LANGUAGE_NAMES),
Q is Q_E of their token groups. Two cells: asked (`langid`: the language-ID prompt, semeval.prompts.langid_ids) and not
asked (`genre_label`: the genre prompt, which never mentions language). 2,000 permutations per cell.

  python experiments/14_language_id.py --paths paths.yaml
  python experiments/14_language_id.py --paths paths.yaml --prompts genre_label --n-perm 200

Needs what experiments/10_ladder_table.py needs, with the language-ID activation files
(semeval.activations.load_langid_activations) in activations_dir. No gold labels are read: the language comes from
the fold file. Writes <outputs_dir>/language_id/<tag>/<prompt>.json with a `_spec` block and the raw null draws
beside it (.nulls.npz). Finished cells are skipped; delete a file to redo it.

Unlike the task rows, the language is not regressed out (it is the signal; only log length is) and the labels are
permuted over all documents (within language the permutation would be the identity). Pooled only.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import yaml

from diagnose_sae.folds import residualise
from diagnose_sae.ladder.deliver import ladder, readout_subspace_E
from diagnose_sae.models import get_profile
from diagnose_sae.readout import label_token_groups
from diagnose_sae.sae import load_unembedding
from diagnose_sae.semeval.activations import load_document_activations, load_langid_activations
from diagnose_sae.semeval.articles import LANGUAGES, token_frame
from diagnose_sae.semeval.prompts import LANGUAGE_NAMES
from diagnose_sae.semeval.released import load_folds

# prompt -> fold part: the language-ID extraction covers train, dev and test (the topic part)
PROMPTS = {"langid": "topic", "genre_label": "gold"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    ap.add_argument("--tag", default="full-chat", help="prompt condition of the genre-prompt activation files")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-token-null", type=int, default=500)
    ap.add_argument("--n-gate-null", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    out_dir = Path(paths["outputs_dir"]) / "language_id" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in a.prompts if not (out_dir / f"{p}.json").exists()]
    if not todo:
        print("all cells done, skipped"); return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    E = load_unembedding(paths["model_dir"], profile)[0].numpy()
    frame_ids, counts = token_frame(Path(paths["semeval_dir"]), tok, Path(paths["outputs_dir"]) / "token_frame.json")
    med = float(np.median(list(counts.values())))
    groups = label_token_groups(LANGUAGE_NAMES, tok, one_char="drop")  # the paper's rule
    Q, sizes = readout_subspace_E(E, groups), [len(g) for g in groups]
    act_dir = Path(paths["activations_dir"])

    for prompt in todo:
        dest = out_dir / f"{prompt}.json"
        acts = (load_langid_activations(act_dir, profile.layer) if prompt == "langid"
                else load_document_activations(act_dir, prompt, a.tag, profile.layer))
        folds = load_folds(PROMPTS[prompt])
        rows = [(u, lg, folds[lg]["assignments"][:, k]) for lg in LANGUAGES
                for k, u in enumerate(folds[lg]["uuids"]) if u in acts]
        missing = sum(len(folds[lg]["uuids"]) for lg in LANGUAGES) - len(rows)
        A = residualise(np.stack([acts[u] for u, _, _ in rows]).astype(np.float64),
                        covariates=[np.log([counts.get(u, med) for u, _, _ in rows])])
        lang = [lg for _, lg, _ in rows]
        rng = np.random.default_rng([a.seed, zlib.crc32(f"langid/{prompt}".encode())])
        r = ladder(A, lang, np.stack([f for _, _, f in rows]), False, Q, E, frame_ids, np.zeros(len(rows), int), rng,
                   n_gate_null=a.n_gate_null, n_token_null=a.n_token_null, n_perm=a.n_perm, group_sizes=sizes,
                   return_nulls=True)
        np.savez(dest.with_suffix(".nulls.npz"), **r.pop("nulls"))
        spec = dict(prompt=prompt, asked=prompt == "langid", model=profile.name, layer=profile.layer,
                    tag=None if prompt == "langid" else a.tag, fold_part=PROMPTS[prompt],
                    classes=LANGUAGES, label_names=LANGUAGE_NAMES,
                    token_groups={c: [tok.decode([i]) for i in g] for c, g in zip(LANGUAGES, groups)},
                    basis="Q_E: readout class rows; token null in groups of the same sizes",
                    covariates=["log length"], permutation="over all documents",
                    n_perm=a.n_perm, n_token_null=a.n_token_null, n_gate_null=a.n_gate_null, seed=a.seed,
                    fold_documents_without_activation=int(missing),
                    pass_rule="token and permutation percentile both > 99; delivered_interval reads the 95% "
                              "interval of the permutation p-value against 0.01")
        dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
        print(f"{prompt}: n {r['n']} rank(Q) {r['r_q']} stability {r['fold_affinity']:.4f} "
              f"(pct {r['affinity_pctile']:.1f}) concept AUC {r['concept_auc']:.4f} gate pct {r['gate_pctile']:.1f} "
              f"tau {r['tau']:.4f} token pct {r['token_pctile']:.1f} perm pct {r['perm_pctile']:.2f} -> "
              f"{'delivered' if r['delivered'] else 'not delivered'} [{r['delivered_interval']}]", flush=True)


if __name__ == "__main__":
    main()
