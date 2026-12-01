"""Perceive and deliver for the presence of persuasion: gold spans against a pool of negative spans (the paper's
presence rows).

Every span is read at the last token of the presence prompt ("Does the text between [[ and ]] use a persuasion
technique? Answer (yes or no):", full manual, chat template). Positives: the gold spans. Negatives, one pool at a
time (data/span_pools/): `random` (unannotated spans matched to the gold spans) and `deepseek_fp` (spans
DeepSeek-V4-Flash marked as persuasive, away from every gold span). As in experiments/12_ladder_yesno.py the
readout is {Yes, yes} against {No, no}: Q is q_E, C one direction per fold (the presence contrast), its token null
two random groups of two tokens. 2,000 permutations per cell.

  python experiments/13_presence.py --paths paths.yaml
  python experiments/13_presence.py --paths paths.yaml --pools random --scopes pooled ru --n-perm 200

Needs what experiments/11_ladder_spans.py needs, with the presence activation files: <tag> for the gold spans,
<tag>-<suffix> for a pool (POOLS). They carry no labels and, for the answer columns, the stored next-token logits.
Writes <outputs_dir>/presence/<tag>/<pool>_<scope>.json with a `_spec` block and the raw null draws beside it
(.nulls.npz). Finished cells are skipped; delete a file to redo it.

Scopes. Pooled: activations residualised for language and log span length, labels permuted within language,
concept AUC within language (pair-weighted; `concept_auc_all_pairs` over all pairs). A language (at least 30
negatives): log span length within the language, the presence contrast partially pooled with the other languages.

Beside the ladder: the answer AUC of the yes/no margin (all pairs; pooled also within language) and the yes rates.
Pooled only: the share of the presence direction in the span of the parents' contrasts among the gold spans
(perceive.share_in_class_span; a span's parent is that of its first technique), and for deepseek_fp the answer AUC
per parent, gold spans of the parent against DeepSeek spans labelled with one of its techniques (parents with at
least 30); the latter needs every negative in data/span_pools/.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import yaml

from diagnose_sae.folds import iter_folds, residualise
from diagnose_sae.ladder.deliver import ladder_yesno, ladder_yesno_borrowed, readout_direction_E
from diagnose_sae.ladder.perceive import direction_auc, fold_directions, group_data, share_in_class_span
from diagnose_sae.models import get_profile
from diagnose_sae.readout import yesno_groups, yesno_margin
from diagnose_sae.sae import load_unembedding
from diagnose_sae.semeval.activations import load_span_activations, span_labels
from diagnose_sae.semeval.articles import LANGUAGES, token_frame
from diagnose_sae.semeval.hierarchy import CHILD_TO_PARENT, PARENTS
from diagnose_sae.semeval.released import load_folds, load_span_pool
from diagnose_sae.stats import auc, strat_auc

# a pool's activation files: one extraction, or several (the DeepSeek pool's train harvest, dev harvest and the
# train-harvest articles SemEval files under dev)
POOLS = {"random": ["random"], "deepseek_fp": ["dsfp", "dsfpdev", "dsfprec"]}
MIN_NEG = 30


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--pools", nargs="+", default=list(POOLS), choices=list(POOLS))
    ap.add_argument("--scopes", nargs="+", default=["pooled"] + LANGUAGES)
    ap.add_argument("--tag", default="full-manual-presence", help="prompt condition of the gold span files")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-token-null", type=int, default=500)
    ap.add_argument("--n-gate-null", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    out_dir = Path(paths["outputs_dir"]) / "presence" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = {p: [s for s in a.scopes if not (out_dir / f"{p}_{s}.json").exists()] for p in a.pools}
    if not any(todo.values()):
        print("all cells done, skipped"); return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    E = load_unembedding(paths["model_dir"], profile)[0].numpy()
    frame_ids, _ = token_frame(Path(paths["semeval_dir"]), tok, Path(paths["outputs_dir"]) / "token_frame.json")
    groups = yesno_groups(tok)
    q, sizes = readout_direction_E(E, groups), [len(g) for g in groups]
    folds = load_folds("gold")
    fold_of = {u: folds[lg]["assignments"][:, k] for lg in LANGUAGES for k, u in enumerate(folds[lg]["uuids"])}
    act_dir = Path(paths["activations_dir"])
    G = load_span_activations(act_dir, a.tag, profile.layer, logits=True)
    gkeep = np.array([u in fold_of for u in G["article"]])
    gold_ids = [i for i, k in zip(G["ids"], gkeep) if k]
    parent = [CHILD_TO_PARENT[t[0]] for t in span_labels(gold_ids, Path(paths["semeval_dir"]))]

    for pool in a.pools:
        if not todo[pool]:
            print(f"{pool}: done, skipped"); continue
        tags = [f"{a.tag}-{s}" for s in POOLS[pool]]
        Nn = load_span_activations(act_dir, tags, profile.layer, logits=True)
        nkeep = np.array([u in fold_of for u in Nn["article"]])
        pool_label = {r["id"]: r["label"] for r in load_span_pool(pool)}
        neg_ids = [i for i, k in zip(Nn["ids"], nkeep) if k]
        not_in_pool = sum(i not in pool_label for i in neg_ids)
        cat = lambda key: np.concatenate([G[key][gkeep], Nn[key][nkeep]])
        A0 = cat("A").astype(np.float64); lang, loglen = cat("lang"), cat("log_length")
        marg = np.concatenate([yesno_margin(S["logits"][k], S["logit_ids"], groups)
                               for S, k in ((G, gkeep), (Nn, nkeep))])
        y = np.r_[np.ones(gkeep.sum()), np.zeros(nkeep.sum())]
        assign = np.stack([fold_of[u] for u in cat("article")])
        cls = parent + [None] * len(neg_ids)
        data = None
        for scope in todo[pool]:
            dest = out_dir / f"{pool}_{scope}.json"
            m = np.ones(len(y), bool) if scope == "pooled" else lang == scope
            if scope != "pooled" and (y[m] == 0).sum() < MIN_NEG:
                print(f"{pool}/{scope}: fewer than {MIN_NEG} negatives, skipped"); continue
            rng = np.random.default_rng([a.seed, zlib.crc32(f"presence/{pool}/{scope}".encode())])
            kw = dict(n_gate_null=a.n_gate_null, n_token_null=a.n_token_null, n_perm=a.n_perm, return_nulls=True)
            if scope == "pooled":
                A = residualise(A0, groups=lang, covariates=[loglen])
                r = ladder_yesno(A, y, assign, q, E, frame_ids, lang, rng, sizes, **kw)
                r["concept_auc_all_pairs"] = direction_auc(A, y, [tr for tr, _ in iter_folds(assign)],
                                                           fold_directions(A, y, assign))
                r["answer_auc_within_language"] = strat_auc(y, marg, lang)[0]
                r["share_in_parent_span"] = share_in_class_span(A, y, cls, list(PARENTS))
                if pool == "deepseek_fp" and not_in_pool:
                    print(f"{pool}: {not_in_pool} negatives not in data/span_pools/, no per-parent answer AUC")
                elif pool == "deepseek_fp":
                    neg_par = np.array([None] * len(parent) + [CHILD_TO_PARENT.get(pool_label[i]) for i in neg_ids])
                    par = np.array(cls, dtype=object); r["type_matched"] = {}
                    for P in PARENTS:
                        k = ((y == 1) & (par == P)) | ((y == 0) & (neg_par == P))
                        if ((y == 0) & (neg_par == P)).sum() >= MIN_NEG:
                            r["type_matched"][P] = dict(n_neg=int(((y == 0) & (neg_par == P)).sum()),
                                                        answer_auc=auc(y[k], marg[k]))
            else:
                if data is None:
                    ms = {lg: lang == lg for lg in LANGUAGES}
                    data = group_data({lg: residualise(A0[k], covariates=[loglen[k]]) for lg, k in ms.items()},
                                      {lg: [["presence"] if v else [] for v in y[k]] for lg, k in ms.items()},
                                      {lg: assign[k] for lg, k in ms.items()}, ["presence"], True)
                rng_o = np.random.default_rng([a.seed, zlib.crc32(f"borrow/presence/{pool}/{scope}".encode())])
                r = ladder_yesno_borrowed(data, scope, q, E, frame_ids, rng, rng_o, sizes, **kw)
                if r is None:
                    print(f"{pool}/{scope}: a fold has no direction, skipped"); continue
                r["concept_auc_all_pairs"] = r["concept_auc"]   # one language: the same pairs
            r.update(n_pos=int(y[m].sum()), n_neg=int((1 - y[m]).sum()), answer_auc=auc(y[m], marg[m]),
                     yes_rate_pos=float((marg[m][y[m] == 1] > 0).mean()),
                     yes_rate_neg=float((marg[m][y[m] == 0] > 0).mean()))
            np.savez(dest.with_suffix(".nulls.npz"), **r.pop("nulls"))
            spec = dict(pool=pool, scope=scope, model=profile.name, layer=profile.layer, tag=a.tag, pool_tags=tags,
                        token_groups={c: [tok.decode([i]) for i in g] for c, g in zip(("yes", "no"), groups)},
                        basis="q_E: unit difference of the readout's class rows; token null in two groups of the "
                              "same sizes",
                        covariates=(["language"] if scope == "pooled" else []) + ["log span length"],
                        n_perm=a.n_perm, n_token_null=a.n_token_null, n_gate_null=a.n_gate_null, seed=a.seed,
                        spans_without_fold=int((~gkeep).sum() + (~nkeep).sum()),
                        negatives_not_in_span_pool_file=int(not_in_pool),
                        pass_rule="token and permutation percentile both > 99; delivered_interval reads the 95% "
                                  "interval of the permutation p-value against 0.01")
            dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
            print(f"{pool}/{scope}: pos {r['n_pos']} neg {r['n_neg']} stability {r['fold_affinity']:.3f} "
                  f"(pct {r['affinity_pctile']:.1f}) concept AUC {r['concept_auc']:.3f} answer AUC "
                  f"{r['answer_auc']:.3f} (yes {r['yes_rate_pos']:.0%} / {r['yes_rate_neg']:.0%}) "
                  f"tau {r['tau']:.4f} token pct {r['token_pctile']:.1f} perm pct {r['perm_pctile']:.2f} -> "
                  f"{'delivered' if r['delivered'] else 'not delivered'} [{r['delivered_interval']}]", flush=True)


if __name__ == "__main__":
    main()
