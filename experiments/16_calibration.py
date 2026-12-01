"""Decide: the model's own answers against gold, raw, with a label-free prior subtracted (PMI), and with offsets
(or one threshold) fitted on the training part of each fold (the paper's calibration rows).

Cells:
  genre_3way              the genre_label answer, argmax of the three class scores
  genre_yn                the three yes/no genre questions, argmax of their margins
  framing:<frame>         each of the 14 yes/no framing questions as its own decision (documents with a frame)
  topic:no_other, :all6   the topic_label answer, Other dropped from gold and decision, or kept (1,926 documents)

Per cell: balanced accuracy raw, PMI, fitted pooled and fitted per language over the three fold assignments (mean,
range, per assignment), its 95% interval and the paired interval of the gain (fitted minus raw) on assignment 0, both
resampled within language; and the fitting-gain null on assignment 0 (ladder.decide.fold_gain_null: each training
part's labels permuted within language, the held-out labels untouched; 2,000 draws). The decision rule counts as
biased when the gain interval excludes 0 and the gain is above the null's 99th percentile.

  python experiments/16_calibration.py --paths paths.yaml --prior outputs/prior_full_chat.json
  python experiments/16_calibration.py --paths paths.yaml --cells genre_3way topic:no_other --n-perm 200

Class scores are the logsumexp of the stored next-token logits (semeval.activations.load_document_logits) over a
class's tokens: `--groups stored` (the paper) takes the token lists the activation files store, `readout` the
readout's rule (readout.label_token_groups; for topic it drops the stored one-character token of
Russia-Ukraine_War); yes/no margins pool {Yes, yes} against {No, no} (readout.yesno_groups). PMI needs the scores
with the article removed: `--prior` (a JSON as written by --compute-prior, which runs the model once per template,
minutes on a GPU or a CPU); without it the PMI column is left out. CPU only otherwise. Writes
<outputs_dir>/calibration/<tag>/<cell>.json (`:` as `_`) with a `_spec` block, and the null draws beside it
(.nulls.npz). Finished cells are skipped; delete a file to redo it.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import yaml
from scipy.special import logsumexp

from diagnose_sae.ladder.decide import (
    balanced_accuracy,
    fit_offsets_coordinate,
    fit_offsets_grid2d,
    fit_threshold,
    fold_gain_null,
    held_out,
    predict_offsets,
    predict_threshold,
    strat_boot_bacc,
)
from diagnose_sae.models import get_profile
from diagnose_sae.readout import label_token_groups, yesno_groups
from diagnose_sae.semeval.activations import load_document_logits
from diagnose_sae.semeval.articles import load_documents
from diagnose_sae.semeval.released import load_folds, load_topic_labels

GENRES = ["opinion", "reporting", "satire"]
FRAMES = ["Capacity_and_resources", "Crime_and_punishment", "Cultural_identity", "Economic",
          "External_regulation_and_reputation", "Fairness_and_equality", "Health_and_safety",
          "Legality_Constitutionality_and_jurisprudence", "Morality", "Policy_prescription_and_evaluation",
          "Political", "Public_opinion", "Quality_of_life", "Security_and_defense"]
CELLS = ["genre_3way", "genre_yn"] + [f"framing:{f}" for f in FRAMES] + ["topic:no_other", "topic:all6"]


def compute_prior(paths: dict, profile, templates: list[str], logit_ids: list[int], device: str) -> dict:
    """Next-token logits (over `logit_ids`) of every template with the article removed: one forward pass each."""
    from diagnose_sae.extract import load_model, read_last
    from diagnose_sae.prompts import chat_ids, manual_block, prior_prompt
    from diagnose_sae.semeval.prompts import load_manual, load_templates
    model, tok = load_model(paths["model_dir"], device=device)
    tmpl = {t: (task, x) for task, d in load_templates().items() for t, x in d.items()}
    manual = load_manual()
    out = {}
    for t in templates:
        task, x = tmpl[t]
        ids = chat_ids(tok, prior_prompt(x, manual_block(manual[task], "full")), profile)
        out[t] = {"label_logits": read_last(model, ids, profile.layer)[1][logit_ids].tolist(), "tokens": len(ids)}
        print(f"prior {t}: {len(ids)} tokens", flush=True)
    return {"label_logit_ids": logit_ids, "manual": "full", "templates": out}


def scores(L: dict, groups: list[list[int]], template: str) -> np.ndarray:
    col = {i: n for n, i in enumerate(L["logit_ids"])}
    X = L["logits"][template]
    # float32 as stored: the logits are bf16-quantised, so offsets on a grid meet exact ties, and the paper broke
    # them at this precision
    lse = lambda x: np.log(np.exp(x - x.max(-1, keepdims=True)).sum(-1)) + x.max(-1)
    return np.stack([lse(X[:, [col[i] for i in g]]) for g in groups], 1)


margin = lambda S: S[..., 0] - S[..., 1]


def prior_scores(prior: dict | None, groups, template: str):
    if prior is None:
        return None
    col = {i: n for n, i in enumerate(prior["label_logit_ids"])}
    lg = np.asarray(prior["templates"][template]["label_logits"])
    return np.array([logsumexp(lg[[col[i] for i in g]]) for g in groups])


def evaluate(S, y, K, assign, lang, prior, fit, predict, rng, n_perm, min_train=0) -> tuple[dict, np.ndarray]:
    """Raw, PMI, fitted pooled and per language (3 assignments) and the gain null on assignment 0."""
    bacc = lambda p: balanced_accuracy(y, p, K)
    raw = predict(S, None)
    share = lambda p: {str(k): float((p == k).mean()) for k in range(K)}
    r = {"raw": dict(bacc=bacc(raw), bacc_ci=strat_boot_bacc(y, raw, K, lang), acc=float((raw == y).mean()),
                     answer_share=share(raw))}
    if prior is not None:
        pmi = predict(S - prior, None)
        r["pmi"] = dict(bacc=bacc(pmi), bacc_ci=strat_boot_bacc(y, pmi, K, lang),
                        gain_ci=strat_boot_bacc(y, pmi, K, lang, ref=raw), acc=float((pmi == y).mean()),
                        answer_share=share(pmi))
    for name, g in (("fitted_folds", None), ("fitted_folds_per_language", lang)):
        reps = [held_out(S, y, assign[:, k], fit, predict, g, min_train) for k in range(assign.shape[1])]
        b = [bacc(p) for p in reps]
        r[name] = dict(bacc=float(np.mean(b)), bacc_by_repeat=b, bacc_range=[min(b), max(b)],
                       bacc_ci=strat_boot_bacc(y, reps[0], K, lang), gain=float(np.mean(b) - r["raw"]["bacc"]),
                       gain_by_repeat=[x - r["raw"]["bacc"] for x in b],
                       gain_ci=strat_boot_bacc(y, reps[0], K, lang, ref=raw), acc=float((reps[0] == y).mean()),
                       answer_share=share(reps[0]))
    fg, null = fold_gain_null(S, y, assign[:, 0], lang, K, rng, n_perm, fit, predict, return_null=True)
    r["fit_gain"] = fg
    r["biased"] = bool(r["fitted_folds"]["gain_ci"][0] > 0 and fg["pctile"] > 99)
    r["n"] = int(len(y))
    r["gold_share"] = share(np.asarray(y))
    return r, null


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=Path, default=Path("paths.yaml"))
    ap.add_argument("--cells", nargs="+", default=CELLS)
    ap.add_argument("--tag", default="full-chat", help="prompt condition (yes/no templates: <tag>-yn)")
    ap.add_argument("--groups", choices=["stored", "readout"], default="stored")
    ap.add_argument("--prior", type=Path, default=None, help="label-free prior (JSON); enables the PMI column")
    ap.add_argument("--compute-prior", action="store_true", help="run the model to write --prior first")
    ap.add_argument("--device", default="cuda:0", help="for --compute-prior")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = yaml.safe_load(a.paths.read_text())
    profile = get_profile(paths.get("model"))
    out_dir = Path(paths["outputs_dir"]) / "calibration" / (a.tag + ("" if a.groups == "stored" else "-readout"))
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in a.cells if not (out_dir / f"{c.replace(':', '_')}.json").exists()]
    if not todo:
        print("all cells done, skipped"); return

    act = Path(paths["activations_dir"])
    D = load_document_logits(act, a.tag, profile.layer, splits=("train", "dev", "test"))
    Y = load_document_logits(act, f"{a.tag}-yn", profile.layer, splits=("train", "dev"))
    if a.compute_prior:
        tids = (["genre_label", "topic_label"] + [f"genre_q_yn_{g}" for g in GENRES]
                + [f"framing_q_yn_{f}" for f in FRAMES])
        a.prior.write_text(json.dumps(compute_prior(paths, profile, tids, Y["logit_ids"], a.device)))
    prior = json.loads(a.prior.read_text()) if a.prior else None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(paths["model_dir"])
    yn = yesno_groups(tok)
    docs = {d.uuid: d for d in load_documents(Path(paths["semeval_dir"]))}
    topic = load_topic_labels()
    fold_of = {part: {u: f["assignments"][:, k] for f in load_folds(part).values() for k, u in enumerate(f["uuids"])}
               for part in ("gold", "topic")}

    def groups_of(task, classes):
        return ([D["token_map"][task][c] for c in classes] if a.groups == "stored"
                else label_token_groups(classes, tok, one_char="drop"))

    for cell in todo:
        task = cell.split(":")[0]
        fit, predict, K, min_train = (lambda S, y: fit_offsets_grid2d(S, y)), predict_offsets, 3, 0
        if task == "topic":
            classes_all = sorted(D["token_map"]["topic"])
            classes = [c for c in classes_all if not (cell.endswith("no_other") and c == "Other")]
            g = groups_of("topic", classes)
            keep = np.array([topic.get(u) in classes and u in fold_of["topic"] for u in D["ids"]])
            S = scores(D, g, "topic_label")[keep]
            y = np.array([classes.index(topic[u]) for u, k in zip(D["ids"], keep) if k])
            ids, lang = [u for u, k in zip(D["ids"], keep) if k], D["lang"][keep]
            pv, K, min_train = prior_scores(prior, g, "topic_label"), len(classes), len(classes)
            fit = lambda S_, y_, K=K: fit_offsets_coordinate(S_, y_, K)
            spec_groups = dict(zip(classes, g))
        elif task == "genre_3way":
            g = groups_of("genre", GENRES)
            keep = np.array([u in fold_of["gold"] and u in docs for u in D["ids"]]) & (D["split"] != "test")
            S = scores(D, g, "genre_label")[keep]
            ids, lang = [u for u, k in zip(D["ids"], keep) if k], D["lang"][keep]
            y = np.array([GENRES.index(docs[u].genre) for u in ids])
            pv, spec_groups = prior_scores(prior, g, "genre_label"), dict(zip(GENRES, g))
        else:
            keep = np.array([u in fold_of["gold"] and u in docs and (task == "genre_yn" or bool(docs[u].framing))
                             for u in Y["ids"]])
            ids, lang = [u for u, k in zip(Y["ids"], keep) if k], Y["lang"][keep]
            spec_groups = dict(zip(("yes", "no"), yn))
            if task == "genre_yn":
                tids = [f"genre_q_yn_{c}" for c in GENRES]
                S = np.stack([margin(scores(Y, yn, t))[keep] for t in tids], 1)
                y = np.array([GENRES.index(docs[u].genre) for u in ids])
                pv = None if prior is None else np.array([margin(prior_scores(prior, yn, t)) for t in tids])
            else:
                f = cell.split(":", 1)[1]
                S = margin(scores(Y, yn, f"framing_q_yn_{f}"))[keep]
                y = np.array([int(f in docs[u].framing) for u in ids])
                pv = None if prior is None else float(margin(prior_scores(prior, yn, f"framing_q_yn_{f}")))
                fit, predict, K = fit_threshold, predict_threshold, 2
        assign = np.stack([fold_of["topic" if task == "topic" else "gold"][u] for u in ids])
        rng = np.random.default_rng([a.seed, zlib.crc32(f"folds:{cell}".encode())])
        r, null = evaluate(S, y, K, assign, lang, pv, fit, predict, rng, a.n_perm, min_train)
        dest = out_dir / f"{cell.replace(':', '_')}.json"
        np.savez(dest.with_suffix(".nulls.npz"), fit_gain=null)
        spec = dict(cell=cell, model=profile.name, layer=profile.layer, tag=a.tag, groups=a.groups,
                    token_groups={c: [tok.decode([i]) for i in v] for c, v in spec_groups.items()},
                    pmi=a.prior is not None, n_perm=a.n_perm, seed=a.seed,
                    fit={"genre": "two free offsets, coarse then fine grid", "topic": "offsets by coordinate ascent",
                         "framing": "one threshold on the margin"}[task.split("_")[0]],
                    protocol="each assignment of the released folds; fitted on the training part of each split, "
                             "scored on its held-out part; intervals on assignment 0, resampled within language",
                    biased_rule="gain interval excludes 0 and fitting-gain null percentile > 99")
        dest.write_text(json.dumps({"_spec": spec, "result": r}, indent=1, ensure_ascii=False))
        x = r["fitted_folds"]
        pmi = f" pmi {r['pmi']['bacc']:.3f}" if "pmi" in r else ""
        print(f"{cell}: n {r['n']} bacc raw {r['raw']['bacc']:.3f}{pmi}"
              + f" fitted {x['bacc']:.3f} per language {r['fitted_folds_per_language']['bacc']:.3f} gain "
              f"{x['gain']:+.3f} [{x['gain_ci'][0]:+.3f}, {x['gain_ci'][1]:+.3f}] null pct "
              f"{r['fit_gain']['pctile']:.2f}"
              f" -> {'biased' if r['biased'] else 'not biased'}", flush=True)


if __name__ == "__main__":
    main()
