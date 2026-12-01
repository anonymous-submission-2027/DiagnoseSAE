"""Deliver read from both sides, for every row of the ladder tables: the concept side (specific tau against its
permutation null) and the score side (eta, the delivered amount, against its permutation and covariance nulls).
Delivered = both sides above the 99th percentile (ladder.deliver.deliver_two_sided).

  --kind doc      the document rows: genre, topic, framing, persuasion (23 techniques), persuasion_parents (6)
  --kind yesno    one question per label: genre (3), framing (14) on the document yes/no files; persuasion (23) on
                  the span yes/no files
  --kind presence gold spans against a negative pool (random, deepseek_fp)
  --kind span     the span rows, readout and concept per parent (--level parent) or per technique (--level technique)
  --kind langid   the document's language, asked (langid) and not asked (genre_label); pooled, labels permuted over
                  all documents, language not regressed out

  python experiments/19_deliver_two_sided.py --paths paths.yaml --kind doc --tasks genre --scopes pooled de
  python experiments/19_deliver_two_sided.py --paths paths.yaml --kind yesno --tasks persuasion --labels Repetition
  python experiments/19_deliver_two_sided.py --paths paths.yaml --kind span --level parent --one-char listed \\
      --tag spanmark-full-chat-lo

Rows, folds, residualisation and the readout are those of the row's own script (experiments/10-14): language and
log length regressed out in the pooled scope, log length within a language, the concept partially pooled across
languages in a language scope. The readout is the exact one (final norm, soft-cap, log-sum-exp over each class's
tokens; readout.LabelReadout) on the raw activations; Q its class rows (Q_E; q_E for a yes/no question).
Specific tau: before C is fitted, the activations are further regressed on the one-hot document gold of the other
tasks (genre, topic, framing; a span inherits its article's), so one task's concept is not credited with another
task's labels. 2,000 permutations (shared by both sides) and 1,000 covariance draws per cell.

Writes <outputs_dir>/deliver_two_sided/<tag>[-onechar-listed]/<name>_<scope>.json with a `_spec` block and the
raw draws beside it (.draws.npz). Finished cells are skipped; delete a file to redo it. A pooled span cell
(36,785 spans) takes a few hours; cells are independent, so run them in parallel.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import yaml

from diagnose_sae.concept import indicator
from diagnose_sae.folds import residualise
from diagnose_sae.ladder.deliver import deliver_two_sided, readout_direction_E, readout_subspace_E
from diagnose_sae.ladder.perceive import group_data
from diagnose_sae.models import get_profile
from diagnose_sae.readout import LabelReadout, label_token_groups, pooled_token_groups, yesno_groups
from diagnose_sae.sae import load_unembedding
from diagnose_sae.semeval.activations import (
    load_document_activations,
    load_langid_activations,
    load_span_activations,
    load_span_question_activations,
    span_labels,
)
from diagnose_sae.semeval.articles import LANGUAGES, load_documents, token_frame
from diagnose_sae.semeval.hierarchy import CHILD_TO_PARENT, PARENT, PARENTS
from diagnose_sae.semeval.prompts import LANGUAGE_NAMES, load_span_questions
from diagnose_sae.semeval.released import load_folds, load_span_pool, load_topic_labels

DOC_TEMPLATE = {"genre": "genre_label", "topic": "topic_label", "framing": "framing_label",
                "persuasion": "persuasion_decl", "persuasion_parents": "persuasion_decl"}
DOC_MULTI = {"genre": False, "topic": False, "framing": True, "persuasion": True, "persuasion_parents": True}
OTHER = ("genre", "topic", "framing")          # the other labelled variables of a document (specific tau)
POOLS = {"random": ["random"], "deepseek_fp": ["dsfp", "dsfpdev", "dsfprec"]}
TECHNIQUES = [t for p in PARENTS for t in PARENT[p]]
MIN_ROWS = 30


class Cell:
    """One row's items: raw activations H (the readout's input), the concept labels, the readout and Q."""

    def __init__(self, name, H, labels, multi, yesno, lang, articles, assign, covs, cov_names, classes, groups,
                 Q, question=None, global_perm=False, lang_dummies=True, extra=None):
        self.name, self.H, self.labels, self.multi, self.yesno = name, H, labels, multi, yesno
        self.lang, self.articles, self.assign, self.covs, self.cov_names = lang, articles, assign, covs, cov_names
        self.classes, self.groups, self.Q, self.question = classes, groups, Q, question
        self.global_perm, self.lang_dummies, self.extra = global_perm, lang_dummies, extra or {}
        y = np.asarray(labels, dtype=float) if yesno else None
        self.Y = np.column_stack([y, 1 - y]) if yesno else indicator(labels, classes, multi)


def doc_gold(docs: dict, topic: dict, own: str | None) -> dict:
    """{other task: {article id: gold}} for the specific-tau regression; `own` is left out."""
    get = {"genre": lambda d: d.genre, "topic": None, "framing": lambda d: d.framing}
    out = {}
    for t in OTHER:
        if t == own:
            continue
        out[t] = topic if t == "topic" else {u: get[t](d) for u, d in docs.items()}
    return out


def other_labels_for(articles, gold: dict) -> dict:
    return {t: [g.get(u) for u in articles] for t, g in gold.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--kind", required=True, choices=["doc", "yesno", "presence", "span", "langid"])
    ap.add_argument("--tasks", nargs="+", default=None, help="doc: genre topic framing persuasion persuasion_parents;"
                                                             " yesno: genre framing persuasion")
    ap.add_argument("--labels", nargs="+", default=None, help="yesno: only these labels' questions")
    ap.add_argument("--pools", nargs="+", default=list(POOLS), choices=list(POOLS))
    ap.add_argument("--level", choices=["parent", "technique"], default="parent", help="span: readout and concept")
    ap.add_argument("--prompts", nargs="+", default=["langid", "genre_label"], help="langid: asked / not asked")
    ap.add_argument("--scopes", nargs="+", default=["pooled"] + LANGUAGES)
    ap.add_argument("--tag", default=None, help="prompt condition of the activation files (default: the row's)")
    ap.add_argument("--one-char", choices=["drop", "listed"], default="drop",
                    help="one-character first tokens in the readout's token groups (readout.label_token_groups)")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-cov", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    act_dir, semeval_dir = Path(paths["activations_dir"]), Path(paths["semeval_dir"])
    default_tag = {"doc": "full-chat", "yesno": "full-chat-yn", "presence": "full-manual-presence",
                   "span": "spanmark-full-chat", "langid": "full-chat"}[a.kind]
    tag = a.tag or default_tag
    cond = tag + ("" if a.one_char == "drop" else "-onechar-listed")
    out_dir = Path(paths["outputs_dir"]) / "deliver_two_sided" / cond
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    E = load_unembedding(paths["model_dir"], profile)[0].numpy()
    _, counts = token_frame(semeval_dir, tok, Path(paths["outputs_dir"]) / "token_frame.json")
    med = float(np.median(list(counts.values())))
    docs = {d.uuid: d for d in load_documents(semeval_dir)}
    topic = load_topic_labels()
    folds = {part: load_folds(part) for part in ("gold", "topic")}
    fold_of = {part: {u: f[lg]["assignments"][:, k] for lg in LANGUAGES for k, u in enumerate(f[lg]["uuids"])}
               for part, f in folds.items()}
    lang_of = {u: lg for lg in LANGUAGES for part in folds for u in folds[part][lg]["uuids"]}
    yn_groups = yesno_groups(tok)
    q_yn = readout_direction_E(E, yn_groups)

    def doc_rows(acts: dict, part: str):
        """document rows in fold order: ids, language, fold assignments, log length"""
        rows = [u for lg in LANGUAGES for u in folds[part][lg]["uuids"] if u in acts]
        return (rows, np.array([lang_of[u] for u in rows]), np.stack([fold_of[part][u] for u in rows]),
                np.log([counts.get(u, med) for u in rows]))

    def span_rows(S: dict):
        keep = np.array([u in fold_of["gold"] for u in S["article"]])
        arts = [u for u, k in zip(S["article"], keep) if k]
        return keep, arts, np.stack([fold_of["gold"][u] for u in arts])

    cells: list[Cell] = []
    if a.kind == "doc":
        for task in a.tasks or list(DOC_TEMPLATE):
            multi, part = DOC_MULTI[task], "topic" if task == "topic" else "gold"
            acts = load_document_activations(act_dir, DOC_TEMPLATE[task], tag, profile.layer)
            gold = (topic if task == "topic" else
                    {u: {"genre": d.genre, "framing": d.framing, "persuasion": d.persuasion,
                         "persuasion_parents": d.persuasion_parents}[task] for u, d in docs.items()})
            # a document with gold but no label (a persuasion document without a technique) stays, as in 10_ladder_table
            ids, lang, assign, loglen = doc_rows({u: v for u, v in acts.items() if gold.get(u) is not None}, part)
            labels = [gold[u] for u in ids]
            classes = sorted({c for lb in labels for c in lb} if multi else set(labels))
            groups = (pooled_token_groups(PARENT, classes, tok, one_char=a.one_char) if task == "persuasion_parents"
                      else label_token_groups(classes, tok, a.one_char))
            cells.append(Cell(task, np.stack([acts[u] for u in ids]), labels, multi, False, lang, ids, assign,
                              [loglen], ["log length"], classes, groups, readout_subspace_E(E, groups),
                              extra=dict(template=DOC_TEMPLATE[task],
                                         other_gold=doc_gold(docs, topic, task.split("_")[0]))))
    elif a.kind == "yesno":
        for task in a.tasks or ["genre", "framing", "persuasion"]:
            if task == "persuasion":
                for t in [t for t in load_span_questions() if a.labels is None or t in a.labels]:
                    S = load_span_question_activations(act_dir, t, tag if a.tag else "spanmark-full-chat-yn",
                                                       profile.layer)
                    keep, arts, assign = span_rows(S)
                    y = [t in g for g in span_labels([i for i, k in zip(S["ids"], keep) if k], semeval_dir)]
                    cells.append(Cell(f"yn_persuasion__{t}", S["A"][keep], y, True, True, S["lang"][keep], arts, assign,
                                      [S["log_length"][keep]], ["log span length"], ["Yes", "No"], yn_groups,
                                      q_yn[:, None],
                                      question=t, extra=dict(other_gold=doc_gold(docs, topic, None))))
                continue
            get = {"genre": lambda d: [d.genre] if d.genre else [], "framing": lambda d: d.framing}[task]
            gold = {u: get(d) for u, d in docs.items()}
            classes = sorted({c for v in gold.values() for c in v})
            for label in [c for c in classes if a.labels is None or c in a.labels]:
                acts = load_document_activations(act_dir, f"{task}_q_yn_{label}", tag, profile.layer)
                ids, lang, assign, loglen = doc_rows({u: v for u, v in acts.items() if gold.get(u)}, "gold")
                covs, names = [loglen], ["log length"]
                if task == "framing":       # the number of gold frames moves every frame's question alike
                    covs.append(np.array([len(gold[u]) for u in ids], float)); names.append("number of gold frames")
                cells.append(Cell(f"yn_{task}__{label}", np.stack([acts[u] for u in ids]),
                                  [label in gold[u] for u in ids],
                                  True, True, lang, ids, assign, covs, names, ["Yes", "No"], yn_groups, q_yn[:, None],
                                  question=label, extra=dict(other_gold=doc_gold(docs, topic, task))))
    elif a.kind == "presence":
        G = load_span_activations(act_dir, tag, profile.layer)
        gk, garts, gassign = span_rows(G)
        for pool in a.pools:
            Nn = load_span_activations(act_dir, [f"{tag}-{s}" for s in POOLS[pool]], profile.layer)
            nk, narts, nassign = span_rows(Nn)
            cat = lambda key: np.concatenate([G[key][gk], Nn[key][nk]])
            y = np.r_[np.ones(gk.sum()), np.zeros(nk.sum())]
            cells.append(Cell(f"presence_{pool}", cat("A"), y, True, True, cat("lang"), garts + narts,
                              np.concatenate([gassign, nassign]), [cat("log_length")], ["log span length"],
                              ["Yes", "No"],
                              yn_groups, q_yn[:, None], question="presence",
                              extra=dict(pool=pool, n_negatives_not_in_pool_file=int(
                                  sum(i not in {r["id"] for r in load_span_pool(pool)}
                                      for i, k in zip(Nn["ids"], nk) if k)),
                                  other_gold=doc_gold(docs, topic, None))))
    elif a.kind == "span":
        S = load_span_activations(act_dir, tag, profile.layer)
        keep, arts, assign = span_rows(S)
        tech = span_labels([i for i, k in zip(S["ids"], keep) if k], semeval_dir)
        if a.level == "parent":
            labels = [sorted({CHILD_TO_PARENT[t] for t in ts}) for ts in tech]
            classes = list(PARENTS); groups = pooled_token_groups(PARENT, classes, tok, one_char=a.one_char)
        else:
            labels, classes = tech, TECHNIQUES
            groups = label_token_groups(classes, tok, a.one_char)
        cells.append(Cell(f"span_{a.level}", S["A"][keep], labels, True, False, S["lang"][keep], arts, assign,
                          [S["log_length"][keep]], ["log span length"], classes, groups, readout_subspace_E(E, groups),
                          extra=dict(other_gold=doc_gold(docs, topic, None))))
    else:   # langid
        groups = label_token_groups(LANGUAGE_NAMES, tok, one_char="drop")      # the paper's rule
        for prompt in a.prompts:
            acts = (load_langid_activations(act_dir, profile.layer) if prompt == "langid"
                    else load_document_activations(act_dir, prompt, tag, profile.layer))
            part = "topic" if prompt == "langid" else "gold"
            ids, lang, assign, loglen = doc_rows(acts, part)
            cells.append(Cell("langid" if prompt == "langid" else "langid_doc", np.stack([acts[u] for u in ids]),
                              list(lang), False, False, lang, ids, assign, [loglen], ["log length"], list(LANGUAGES),
                              groups, readout_subspace_E(E, groups), global_perm=True, lang_dummies=False,
                              extra=dict(prompt=prompt, asked=prompt == "langid", label_names=LANGUAGE_NAMES,
                                         other_gold=doc_gold(docs, topic, None))))

    for c in cells:
        todo = [s for s in a.scopes if not (out_dir / f"{c.name}_{s}.json").exists()]
        if c.global_perm:
            todo = [s for s in todo if s == "pooled"]
        if not todo:
            print(f"{c.name}: done, skipped"); continue
        ro = LabelReadout(paths["model_dir"], c.classes, tok, groups=c.groups, profile=profile)
        H = c.H.astype(np.float64)
        other_all = other_labels_for(c.articles, c.extra["other_gold"])
        data = None
        for scope in todo:
            dest = out_dir / f"{c.name}_{scope}.json"
            m = np.ones(len(H), bool) if scope == "pooled" else c.lang == scope
            yt = c.Y[m]
            if c.yesno and (m.sum() < MIN_ROWS or not 0 < yt[:, 0].sum() < len(yt)
                            or (c.name.startswith("presence") and (yt[:, 0] == 0).sum() < MIN_ROWS)):
                print(f"{c.name}/{scope}: too few rows or one side empty, skipped"); continue
            rng = np.random.default_rng([a.seed, zlib.crc32(f"two_sided/{c.name}/{scope}".encode())])
            labels_m = [l for l, k in zip(c.labels, m) if k] if not c.yesno else np.asarray(c.labels, float)[m]
            kw = dict(yesno=c.yesno, Y=yt, n_perm=a.n_perm, n_cov=a.n_cov, return_nulls=True)
            if scope == "pooled":
                A = residualise(H, groups=c.lang if c.lang_dummies else None, covariates=c.covs)
                r = deliver_two_sided(A, H, labels_m, c.assign, c.multi, c.Q, ro,
                                      None if c.global_perm else c.lang, rng,
                                      other_labels=other_all, **kw)
            else:
                if data is None:
                    ms = {lg: c.lang == lg for lg in LANGUAGES}
                    lab_by = ({lg: [[c.question] if v else [] for v in np.asarray(c.labels)[k]] for lg, k in ms.items()}
                              if c.yesno else {lg: [l for l, t in zip(c.labels, k) if t] for lg, k in ms.items()})
                    data = group_data({lg: residualise(H[k], covariates=[v[k] for v in c.covs])
                                       for lg, k in ms.items()},
                                      lab_by, {lg: c.assign[k] for lg, k in ms.items()},
                                      [c.question] if c.yesno else c.classes, True if c.yesno else c.multi)
                    others_by = {lg: {t: [v for v, t_ in zip(vals, k) if t_] for t, vals in other_all.items()}
                                 for lg, k in ms.items()}
                rng_o = np.random.default_rng([a.seed, zlib.crc32(f"borrow/two_sided/{c.name}/{scope}".encode())])
                try:
                    r = deliver_two_sided(data[scope]["A"], H[m], labels_m, c.assign[m], c.multi, c.Q, ro, None, rng,
                                          other_labels=others_by,
                                          borrow=dict(data=data, target=scope, rng_others=rng_o),
                                          **kw)
                except ValueError as e:
                    print(f"{c.name}/{scope}: {e}, skipped"); continue
            np.savez_compressed(dest.with_suffix(".draws.npz"), **r.pop("draws"))
            spec = dict(kind=a.kind, name=c.name, question=c.question, scope=scope, model=profile.name,
                        layer=profile.layer, tag=tag, one_char=a.one_char,
                        unit="span" if "span" in c.cov_names[0] else "document", classes=c.classes,
                        token_groups={k: [tok.decode([i]) for i in g] for k, g in zip(c.classes, c.groups)},
                        n_rows=int(m.sum()), n_positive=int(yt[:, 0].sum()) if c.yesno else None,
                        covariates=(["language"] if scope == "pooled" and c.lang_dummies else []) + c.cov_names,
                        permutation="over all documents" if c.global_perm else "within language",
                        specific_tau_residualised_on=list(c.extra["other_gold"]),
                        other_gold_level="document (a span: its article's)",
                        n_perm=a.n_perm, n_cov=a.n_cov, seed=a.seed,
                        **{k: v for k, v in c.extra.items() if k != "other_gold"},
                        pass_rule="concept side: specific tau above the 99th percentile of its permutation null; "
                                  "score side: eta above the 99th of its permutation and covariance nulls; "
                                  "delivered = both")
            dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
            o, nl = r["observed"], r["nulls"]["eta_share"]
            print(f"{c.name}/{scope}: n {m.sum()} tau {r['tau']:.4f} specific {r['specific_tau']:.4f} "
                  f"(pct {r['specific_tau_null']['pctile']:.2f}) | eta {o['eta_share']:.3f} perm "
                  f"{nl['permutation']['pctile']:.2f} cov {nl['covariance']['pctile']:.2f} | "
                  f"changed {o['changed']:.3f} "
                  f"-> {r['reading']}", flush=True)


if __name__ == "__main__":
    main()
