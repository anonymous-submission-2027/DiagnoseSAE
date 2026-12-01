"""Perceive and deliver for the persuasion spans (the paper's ladder table, span rows).

Every gold span is read at the last token of its own prompt (the article with the span marked).
Two choices define a row:

  --readout   technique_mean  Q has one row per PARENT: the mean unembedding row of all first
                              tokens of the parent's techniques (the prompt lists techniques)
              technique_all   Q has one row per TECHNIQUE
  --concept   parent | technique: the labels the concept subspace C is fitted on

  python experiments/11_ladder_spans.py --paths paths.yaml --readout technique_mean --concept parent

The span activation files carry no labels: each span's gold techniques are read from your SemEval
copy and joined by span id. A span inherits its article's fold.

Pooled: activations residualised for language and log span length, labels permuted within
language. A language: class contrasts partially pooled with the other languages. 2,000
permutations per cell; the pooled cells with 23 techniques take about 130 CPU-hours each, so run
cells separately (--scopes) and, for those, several --seed streams whose null draws (.nulls.npz)
can be concatenated.

Writes <outputs_dir>/ladder_spans/<tag>/<readout>_c-<concept>_<scope>[_seed<s>].json and .nulls.npz.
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
from diagnose_sae.semeval.activations import load_span_activations, span_labels
from diagnose_sae.semeval.articles import LANGUAGES, token_frame
from diagnose_sae.semeval.hierarchy import CHILD_TO_PARENT, PARENT, PARENTS
from diagnose_sae.semeval.released import load_folds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--readout", choices=["technique_mean", "technique_all"], required=True)
    ap.add_argument("--concept", choices=["parent", "technique"], required=True)
    ap.add_argument("--scopes", nargs="+", default=["pooled"] + LANGUAGES)
    ap.add_argument("--tag", default="spanmark-full-chat", help="prompt condition of the span activation files")
    ap.add_argument("--one-char", choices=["drop", "listed"], default="drop")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-token-null", type=int, default=500)
    ap.add_argument("--n-gate-null", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    cond = a.tag + ("" if a.one_char == "drop" else "-onechar-listed")
    out_dir = Path(paths["outputs_dir"]) / "ladder_spans" / cond
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    E = load_unembedding(paths["model_dir"], profile)[0].numpy()
    frame_ids, _ = token_frame(Path(paths["semeval_dir"]), tok, Path(paths["outputs_dir"]) / "token_frame.json")
    S = load_span_activations(Path(paths["activations_dir"]), a.tag, profile.layer)
    folds = load_folds("gold")
    fold_of = {u: folds[lg]["assignments"][:, k] for lg in LANGUAGES for k, u in enumerate(folds[lg]["uuids"])}
    keep = np.array([u in fold_of for u in S["article"]])
    A0 = S["A"][keep].astype(np.float64); lang = S["lang"][keep]; loglen = S["log_length"][keep]
    assign = np.stack([fold_of[u] for u in S["article"][keep]])
    tech = span_labels([i for i, k in zip(S["ids"], keep) if k], Path(paths["semeval_dir"]))
    labels = [sorted({CHILD_TO_PARENT[t] for t in ts}) for ts in tech] if a.concept == "parent" else tech
    all_classes = sorted({c for lb in labels for c in lb})
    # Q follows the readout choice, not the concept labels
    techniques = [t for p in PARENTS for t in PARENT[p]]
    names = techniques if a.readout == "technique_all" else list(PARENTS)
    groups = (label_token_groups(techniques, tok, a.one_char) if a.readout == "technique_all"
              else pooled_token_groups(PARENT, PARENTS, tok, one_char=a.one_char))
    Q, sizes = readout_subspace_E(E, groups), [len(g) for g in groups]
    data = None
    for scope in a.scopes:
        dest = out_dir / (f"{a.readout}_c-{a.concept}_{scope}" + (f"_seed{a.seed}" if a.seed else "") + ".json")
        if dest.exists():
            print(f"{dest.stem}: done, skipped"); continue
        m = np.ones(len(A0), bool) if scope == "pooled" else lang == scope
        lab = [lb for lb, k in zip(labels, m) if k]
        rng = np.random.default_rng([a.seed, zlib.crc32(scope.encode())])
        kw = dict(n_gate_null=a.n_gate_null, n_token_null=a.n_token_null, n_perm=a.n_perm, group_sizes=sizes,
                  return_nulls=True)
        if scope == "pooled":
            r = ladder(residualise(A0, groups=lang, covariates=[loglen]), lab, assign, True, Q, E, frame_ids, lang,
                       rng, **kw)
        else:
            if data is None:
                ms = {lg: lang == lg for lg in LANGUAGES}
                data = group_data({lg: residualise(A0[k], covariates=[loglen[k]]) for lg, k in ms.items()},
                                  {lg: [lb for lb, t in zip(labels, k) if t] for lg, k in ms.items()},
                                  {lg: assign[k] for lg, k in ms.items()}, all_classes, True)
            rng_o = np.random.default_rng([a.seed, zlib.crc32(f"borrow/{scope}".encode())])
            r = ladder_borrowed(data, scope, lab, all_classes, True, Q, E, frame_ids, rng, rng_o, **kw)
        np.savez(dest.with_suffix(".nulls.npz"), **r.pop("nulls"))
        shown = {c: [tok.decode([i]) for i in g] for c, g in zip(names, groups)}
        spec = dict(readout=a.readout, concept=a.concept, scope=scope, model=profile.name, layer=profile.layer,
                    tag=a.tag, q_rows=names, token_groups=shown,
                    one_char=a.one_char, n_perm=a.n_perm, n_token_null=a.n_token_null, n_gate_null=a.n_gate_null,
                    seed=a.seed, spans_without_fold=int((~keep).sum()),
                    pass_rule="token and permutation percentile both > 99; delivered_interval reads the 95% "
                              "interval of the permutation p-value against 0.01")
        dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
        print(f"{dest.stem}: n {r['n']} rank(Q) {r['r_q']} stability {r['fold_affinity']:.3f} "
              f"concept AUC {r['concept_auc']:.3f} gate pct {r['gate_pctile']:.1f} tau {r['tau']:.4f} "
              f"token pct {r['token_pctile']:.1f} perm pct {r['perm_pctile']:.2f} -> "
              f"{'delivered' if r['delivered'] else 'not delivered'} [{r['delivered_interval']}]", flush=True)


if __name__ == "__main__":
    main()
