"""Perceive and deliver with one question per label (the paper's yes/no rows): genre (3 questions) and framing
(14) per document, persuasion (23 technique questions) per marked span; pooled and per language.

Each label is read from the prompt that asks about it ("<task>_q_yn_<label>"), on that prompt's activations.
The readout scores {Yes, yes} against {No, no} (readout.yesno_groups), so Q is one direction, q_E: the
unit difference of the two class rows; its token null draws random tokens in two groups of the same sizes.
C is one direction per fold (the label's contrast), so tau per fold is (c . q_E)^2 and stability the mean
squared cosine between the folds' directions. 2,000 permutations per cell.

  python experiments/12_ladder_yesno.py --paths paths.yaml
  python experiments/12_ladder_yesno.py --paths paths.yaml --tasks genre --scopes pooled de --n-perm 200
  python experiments/12_ladder_yesno.py --paths paths.yaml --tasks persuasion --labels Repetition Doubt

Needs what experiments/10_ladder_table.py needs, with the yes/no activation files: the document files
(--tag) for genre and framing, the span yes/no files (--span-tag; data/prompts/span_questions.yaml holds the
questions) for persuasion. The span files carry no labels: each span's gold techniques are read from your
SemEval copy and joined by span id, and a span inherits its article's fold. Writes
<outputs_dir>/ladder_yesno/<tag>/<task>_<label>_<scope>.json with a `_spec` block and the raw null draws
beside it (.nulls.npz). Finished cells are skipped; delete a file to redo it.

Scopes. Pooled: each question's activations residualised for language, log length (documents: of the
article in tokens; spans: of the span in characters) and (framing) the number of gold frames, labels
permuted within language, concept AUC within language. A language: the same covariates within the
language; the label's contrast partially pooled with the other languages (ladder.deliver.ladder_yesno_borrowed),
concept AUC over the language's items. A pooled span cell (36,785 spans) takes a few hours per technique at
2,000 draws; cells are independent, so run them in parallel (--labels, --scopes).
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import yaml

from diagnose_sae.folds import residualise
from diagnose_sae.ladder.deliver import ladder_yesno, ladder_yesno_borrowed, readout_direction_E
from diagnose_sae.ladder.perceive import group_data
from diagnose_sae.models import get_profile
from diagnose_sae.readout import yesno_groups
from diagnose_sae.sae import load_unembedding
from diagnose_sae.semeval.activations import load_document_activations, load_span_question_activations, span_labels
from diagnose_sae.semeval.articles import LANGUAGES, load_documents, token_frame
from diagnose_sae.semeval.prompts import load_span_questions
from diagnose_sae.semeval.released import load_folds

LABELS = {"genre": lambda d: [d.genre] if d.genre else [], "framing": lambda d: d.framing}
TASKS = list(LABELS) + ["persuasion"]
# the number of gold frames moves every frame's question alike; regressed out with length
COUNT_COVARIATE = {"genre": False, "framing": True, "persuasion": False}


def document_cell(task: str, label: str, a, paths: dict, profile, docs: dict, folds: dict, counts: dict):
    """Rows of one document question: activations, gold, language, fold assignments, covariates."""
    labels_of = {u: LABELS[task](d) for u, d in docs.items()}
    acts = load_document_activations(Path(paths["activations_dir"]), f"{task}_q_yn_{label}", a.tag, profile.layer)
    rows = [(u, lang, folds[lang]["assignments"][:, k]) for lang in LANGUAGES
            for k, u in enumerate(folds[lang]["uuids"]) if u in acts and labels_of.get(u)]
    missing = sum(len(folds[lang]["uuids"]) for lang in LANGUAGES) - len(rows)
    med = float(np.median(list(counts.values())))
    A0 = np.stack([acts[u] for u, _, _ in rows]).astype(np.float64)
    y = np.array([label in labels_of[u] for u, _, _ in rows], dtype=float)
    lang = np.array([lg for _, lg, _ in rows]); assign = np.stack([f for _, _, f in rows])
    cov = [np.log([counts.get(u, med) for u, _, _ in rows])]
    names = ["log length"]
    if COUNT_COVARIATE[task]:
        cov.append(np.array([len(labels_of[u]) for u, _, _ in rows], dtype=float))
        names.append("number of gold frames")
    return A0, y, lang, assign, cov, names, dict(fold_documents_without_activation_or_label=int(missing))


def span_cell(label: str, a, paths: dict, profile, fold_of: dict):
    """Rows of one technique's span question: every gold span with a fold, its gold joined by span id."""
    S = load_span_question_activations(Path(paths["activations_dir"]), label, a.span_tag, profile.layer)
    keep = np.array([u in fold_of for u in S["article"]])
    gold = span_labels([i for i, k in zip(S["ids"], keep) if k], Path(paths["semeval_dir"]))
    A0 = S["A"][keep].astype(np.float64)
    y = np.array([label in g for g in gold], dtype=float)
    assign = np.stack([fold_of[u] for u in S["article"][keep]])
    return (A0, y, S["lang"][keep], assign, [S["log_length"][keep]], ["log span length"],
            dict(spans_without_fold=int((~keep).sum()), n_spans=int(keep.sum())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--labels", nargs="+", default=None, help="only these labels' questions")
    ap.add_argument("--scopes", nargs="+", default=["pooled"] + LANGUAGES)
    ap.add_argument("--tag", default="full-chat-yn", help="prompt condition of the document activation files")
    ap.add_argument("--span-tag", default="spanmark-full-chat-yn", help="prompt condition of the span yes/no files")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-token-null", type=int, default=500)
    ap.add_argument("--n-gate-null", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    E = load_unembedding(paths["model_dir"], profile)[0].numpy()
    frame_ids, counts = token_frame(Path(paths["semeval_dir"]), tok, Path(paths["outputs_dir"]) / "token_frame.json")
    docs = {d.uuid: d for d in load_documents(Path(paths["semeval_dir"]))}
    groups = yesno_groups(tok)
    q, sizes = readout_direction_E(E, groups), [len(g) for g in groups]
    folds = load_folds("gold")
    fold_of = {u: folds[lg]["assignments"][:, k] for lg in LANGUAGES for k, u in enumerate(folds[lg]["uuids"])}

    for task in a.tasks:
        tag = a.span_tag if task == "persuasion" else a.tag
        out_dir = Path(paths["outputs_dir"]) / "ladder_yesno" / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        if task == "persuasion":
            classes = list(load_span_questions())
        else:
            classes = sorted({c for d in docs.values() for c in LABELS[task](d)})
        for label in [c for c in classes if a.labels is None or c in a.labels]:
            todo = [s for s in a.scopes if not (out_dir / f"{task}_{label}_{s}.json").exists()]
            if not todo:
                print(f"{task}/{label}: done, skipped"); continue
            template = f"{task}_q_yn_{label}"
            if task == "persuasion":
                A0, y, lang, assign, cov, cov_names, extra = span_cell(label, a, paths, profile, fold_of)
            else:
                A0, y, lang, assign, cov, cov_names, extra = document_cell(task, label, a, paths, profile, docs,
                                                                            folds, counts)
            data = None
            for scope in todo:
                dest = out_dir / f"{task}_{label}_{scope}.json"
                m = np.ones(len(y), bool) if scope == "pooled" else lang == scope
                if not 0 < y[m].sum() < m.sum():
                    print(f"{task}/{label}/{scope}: one class only, skipped"); continue
                rng = np.random.default_rng([a.seed, zlib.crc32(f"yesno/{task}/{label}/{scope}".encode())])
                kw = dict(n_gate_null=a.n_gate_null, n_token_null=a.n_token_null, n_perm=a.n_perm,
                          return_nulls=True)
                if scope == "pooled":
                    r = ladder_yesno(residualise(A0, groups=lang, covariates=cov), y, assign, q, E, frame_ids, lang,
                                     rng, sizes, **kw)
                else:
                    if data is None:
                        ms = {lg: lang == lg for lg in LANGUAGES}
                        data = group_data({lg: residualise(A0[k], covariates=[c[k] for c in cov])
                                           for lg, k in ms.items()},
                                          {lg: [[label] if v else [] for v in y[k]] for lg, k in ms.items()},
                                          {lg: assign[k] for lg, k in ms.items()}, [label], True)
                    rng_o = np.random.default_rng([a.seed, zlib.crc32(f"borrow/yesno/{task}/{label}/{scope}".encode())])
                    r = ladder_yesno_borrowed(data, scope, q, E, frame_ids, rng, rng_o, sizes, **kw)
                    if r is None:
                        print(f"{task}/{label}/{scope}: a fold has no direction, skipped"); continue
                np.savez(dest.with_suffix(".nulls.npz"), **r.pop("nulls"))
                spec = dict(task=task, label=label, scope=scope, model=profile.name, layer=profile.layer, tag=tag,
                            template=template, unit="span" if task == "persuasion" else "document",
                            n_positive=int(y[m].sum()),
                            token_groups={c: [tok.decode([i]) for i in g] for c, g in zip(("yes", "no"), groups)},
                            basis="q_E: unit difference of the readout's class rows; token null in two groups of "
                                  "the same sizes",
                            covariates=(["language"] if scope == "pooled" else []) + cov_names,
                            n_perm=a.n_perm, n_token_null=a.n_token_null, n_gate_null=a.n_gate_null, seed=a.seed,
                            **extra,
                            pass_rule="token and permutation percentile both > 99; delivered_interval reads the "
                                      "95% interval of the permutation p-value against 0.01")
                dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
                print(f"{task}/{label}/{scope}: n {r['n']} stability {r['fold_affinity']:.3f} "
                      f"(pct {r['affinity_pctile']:.1f}) concept AUC {r['concept_auc']:.3f} "
                      f"gate pct {r['gate_pctile']:.1f} tau {r['tau']:.4f} token pct {r['token_pctile']:.1f} "
                      f"perm pct {r['perm_pctile']:.2f} -> {'delivered' if r['delivered'] else 'not delivered'} "
                      f"[{r['delivered_interval']}]", flush=True)


if __name__ == "__main__":
    main()
