"""Reader for the stored read-position activations.

One file per language and split, written by the extraction step and released for the paper's cells:

    semeval_<lang>_<split>_promptread_layer<L>_<tag>.pt      a torch-saved dict with
      activations   (n_documents, n_templates, d)  residual after block L at the last prompt token
      template_id   the n_templates template ids (data/prompts/templates.yaml)
      ids           the n_documents article ids
      label_logits  (n_documents, n_templates, m) next-token logits over the vocabulary ids
                    `label_logit_ids`; `label_token_map` the class token lists used at extraction
                    (load_document_logits)

Span files, one activation per marked span:

    semeval_<lang>_<split>_spanread_layer<L>_<tag>.pt
      activations    (n_spans, d)
      ids            span ids "<article id>:<start>:<end>" (raw SemEval character offsets)
      article_uuid   the n_spans article ids;  char_span  the (start, end) offsets
      label_logits   (n_spans, m) next-token logits over the vocabulary ids `label_logit_ids`
                     (the presence files; read with logits=True)

Negative spans (data/span_pools/) are stored the same way, with the pool's span ids.

Span yes/no files (tag `spanmark-full-chat-yn`): every gold span read under each of the 23 technique
questions (data/prompts/span_questions.yaml), the same spans in the same order as the `spanmark-full-chat`
file of the language and split:

    semeval_<lang>_<split>_spanread_layer<L>_spanmark-full-chat-yn.pt
      activations    (n_spans, 23, d) float16, one per question, in `template_id` order
      template_id    "persuasion_q_yn_<technique>" x 23;  techniques;  questions {technique: text}
      margin         (n_spans, 23) the answer margin log P(Yes, yes) - log P(No, no); yes_lse, no_lse
      ids, span_row, article_uuid, char_span   as the span files     (load_span_question_activations)

Language-ID prompt (semeval.prompts.langid_ids), one activation per document:

    semeval_<lang>_<split>_langidread_layer<L>.pt      activations (n_documents, d), ids

The span files carry no gold labels (SemEval's annotations cannot be redistributed): the labels
are joined from your own SemEval copy by span id (`span_labels`, semeval.articles.load_spans).

<tag> names the prompt condition (spans: `spanmark-full-chat`, `spanmark-full-chat-lo`; presence:
`full-manual-presence`, `-random`, `-dsfp`, `-dsfpdev`, `-dsfprec`):
`full-chat` is the paper's main one (full manual, chat
template); `names-chat` the short prompt; `full-chat-lo` the same with prompts.LABEL_ONLY added.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SPLITS = ("train", "dev", "test")


def load_document_activations(act_dir: Path, template_id: str, tag: str = "full-chat", layer: int = 41,
                              languages=("en", "fr", "de", "it", "pl", "ru"), splits=SPLITS) -> dict[str, np.ndarray]:
    """{article id: (d,) float32 activation} for one template, over the splits present."""
    import torch
    out: dict[str, np.ndarray] = {}
    for lang in languages:
        for split in splits:
            p = Path(act_dir) / f"semeval_{lang}_{split}_promptread_layer{layer}_{tag}.pt"
            if not p.exists():
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            if template_id not in d["template_id"]:
                raise KeyError(f"{p.name} has no template {template_id!r}: {d['template_id']}")
            A = d["activations"][:, d["template_id"].index(template_id), :].float().numpy()
            out.update({str(u): A[k] for k, u in enumerate(d["ids"])})
    if not out:
        raise FileNotFoundError(f"no activation files with tag {tag!r} and layer {layer} under {act_dir}")
    return out


def load_document_logits(act_dir: Path, tag: str = "full-chat", layer: int = 41,
                         languages=("en", "fr", "de", "it", "pl", "ru"), splits=SPLITS) -> dict:
    """The stored next-token logits of the document files, in file order (split, then language): `ids`,
    `lang` and `split` arrays, `logits` {template id: (n, m) float32} over the vocabulary ids
    `logit_ids`, and `token_map`, the class token lists the files store ({task: {class: ids}})."""
    import torch
    ids, lang, spl, L, tids, lids, tmap = [], [], [], [], None, None, None
    for split in splits:
        for lg in languages:
            p = Path(act_dir) / f"semeval_{lg}_{split}_promptread_layer{layer}_{tag}.pt"
            if not p.exists():
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            here = [int(i) for i in d["label_logit_ids"]]
            if (lids is not None and here != lids) or (tids is not None and list(d["template_id"]) != tids):
                raise ValueError(f"{p.name}: label_logit_ids or templates differ from the other files")
            lids, tids, tmap = here, list(d["template_id"]), tmap or d.get("label_token_map")
            L.append(d["label_logits"].float().numpy())
            ids += [str(u) for u in d["ids"]]; lang += [lg] * len(d["ids"]); spl += [split] * len(d["ids"])
    if not L:
        raise FileNotFoundError(f"no activation files with tag {tag!r} and layer {layer} under {act_dir}")
    L = np.concatenate(L)
    return dict(ids=ids, lang=np.array(lang), split=np.array(spl), logits={t: L[:, j] for j, t in enumerate(tids)},
                logit_ids=lids,
                token_map={t: {c: [int(i) for i in v] for c, v in m.items()} for t, m in (tmap or {}).items()})


def load_langid_activations(act_dir: Path, layer: int = 41,
                            languages=("en", "fr", "de", "it", "pl", "ru")) -> dict[str, np.ndarray]:
    """{article id: (d,) float32 activation} at the language-ID prompt, over every split present."""
    import torch
    out: dict[str, np.ndarray] = {}
    for lang in languages:
        for split in SPLITS:
            p = Path(act_dir) / f"semeval_{lang}_{split}_langidread_layer{layer}.pt"
            if p.exists():
                d = torch.load(p, map_location="cpu", weights_only=False)
                out.update({str(u): a for u, a in zip(d["ids"], d["activations"].float().numpy())})
    if not out:
        raise FileNotFoundError(f"no language-ID activation files for layer {layer} under {act_dir}")
    return out


def load_span_activations(act_dir: Path, tag: str | list[str] = "spanmark-full-chat", layer: int = 41,
                          languages=("en", "fr", "de", "it", "pl", "ru"), splits=("train", "dev"),
                          logits: bool = False) -> dict:
    """All spans in file order (language, split, then tag when `tag` is a list): `A` (n, d) float32,
    `lang`, `article` and `log_length` (log of the span's length in characters) arrays, and `ids`.
    logits=True adds `logits` (n, m) float32 and their vocabulary ids `logit_ids`. No labels: see
    `span_labels`."""
    import torch
    A, L, lang, art, ids, loglen, lids = [], [], [], [], [], [], None
    for lg in languages:
        for split in splits:
            for t in [tag] if isinstance(tag, str) else tag:
                p = Path(act_dir) / f"semeval_{lg}_{split}_spanread_layer{layer}_{t}.pt"
                if not p.exists():
                    continue
                d = torch.load(p, map_location="cpu", weights_only=False)
                A.append(d["activations"].float().numpy())
                lang += [lg] * len(d["ids"])
                art += [str(u) for u in d["article_uuid"]]
                ids += [str(u) for u in d["ids"]]
                loglen += [np.log(max(1, b - a)) for a, b in d["char_span"]]
                if logits:
                    here = [int(i) for i in d["label_logit_ids"]]
                    if lids is not None and here != lids:
                        raise ValueError(f"{p.name}: label_logit_ids differ from the other files")
                    lids = here; L.append(d["label_logits"].float().numpy())
    if not A:
        raise FileNotFoundError(f"no span activation files with tag {tag!r} and layer {layer} under {act_dir}")
    out = dict(A=np.concatenate(A), lang=np.array(lang), article=np.array(art), log_length=np.array(loglen), ids=ids)
    if logits:
        out.update(logits=np.concatenate(L), logit_ids=lids)
    return out


def load_span_question_activations(act_dir: Path, template_id: str, tag: str = "spanmark-full-chat-yn",
                                   layer: int = 41, languages=("en", "fr", "de", "it", "pl", "ru"),
                                   splits=("train", "dev")) -> dict:
    """The span yes/no files, for ONE question (template id "persuasion_q_yn_<technique>" or the technique
    name): as `load_span_activations` (`A`, `lang`, `article`, `log_length`, `ids`), plus `margin`, the
    model's answer margin under that question, and `questions`, the file's question texts."""
    import torch
    A, M, lang, art, ids, loglen, questions = [], [], [], [], [], [], None
    for lg in languages:
        for split in splits:
            p = Path(act_dir) / f"semeval_{lg}_{split}_spanread_layer{layer}_{tag}.pt"
            if not p.exists():
                continue
            d = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
            tids = list(d["template_id"])
            key = template_id if template_id in tids else f"persuasion_q_yn_{template_id}"
            if key not in tids:
                raise KeyError(f"{p.name} has no question {template_id!r}: {tids}")
            j = tids.index(key)
            A.append(d["activations"][:, j, :].float().numpy()); M.append(d["margin"][:, j].float().numpy())
            lang += [lg] * len(d["ids"])
            art += [str(u) for u in d["article_uuid"]]
            ids += [str(u) for u in d["ids"]]
            loglen += [np.log(max(1, b - a)) for a, b in d["char_span"]]
            if questions is None:
                questions = dict(d["questions"])
    if not A:
        raise FileNotFoundError(f"no span yes/no files with tag {tag!r} and layer {layer} under {act_dir}")
    return dict(A=np.concatenate(A), margin=np.concatenate(M), lang=np.array(lang), article=np.array(art),
                log_length=np.array(loglen), ids=ids, questions=questions)


def span_labels(ids: list[str], semeval_dir: Path) -> list[list[str]]:
    """The gold techniques of each span id ("<article id>:<start>:<end>"), read from the SemEval
    release (semeval.articles.load_spans). Raises if a span id is not among the release's gold spans:
    the activation files and the data copy then do not belong together."""
    from .articles import load_spans
    gold = {s["id"]: s["techniques"] for s in load_spans(Path(semeval_dir))}
    missing = [i for i in ids if i not in gold]
    if missing:
        raise KeyError(f"{len(missing)} of {len(ids)} span ids are not gold spans of {semeval_dir} "
                       f"(first: {missing[:3]})")
    return [list(gold[i]) for i in ids]
