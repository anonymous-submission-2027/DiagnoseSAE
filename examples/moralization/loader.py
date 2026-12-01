"""Data loaders for the Moralization Corpus (Becker et al., LREC 2026): `testset_LREC2026.json` of the corpus
repository -> the items the task files feed to `diagnose-sae` (runner.py: {id, text, label, group, ...}).
The only dataset-specific code of this example; the prompts are in prompts/*.yaml."""
from __future__ import annotations

import json
from collections import defaultdict

FOUNDATIONS = ["Fürsorge", "Fairness", "Loyalität", "Autorität", "Reinheit", "Freiheit"]
# the corpus annotates each foundation by one of its two poles
KEYMAP = {"Fürsorge": "Fürsorge", "Schaden": "Fürsorge", "Fairness": "Fairness", "Betrug": "Fairness",
          "Loyalität": "Loyalität", "Verrat": "Loyalität", "Autorität": "Autorität",
          "Untergrabung von Autorität": "Autorität", "Reinheit": "Reinheit", "Verfall": "Reinheit",
          "Freiheit": "Freiheit", "Unterdrückung": "Freiheit"}


def _rows(data: str) -> list[dict]:
    return json.load(open(data))


def binary(data: str, split: str = "test") -> list[dict]:
    """Does the snippet contain a moralisation? One item per snippet of `split`; label Ja / Nein; group = genre."""
    return [{"id": x["text_id"], "text": x["text"], "label": "Ja" if x["contains_moralization"] else "Nein",
             "group": x["genre"], "genre": x["genre"], "split": x["split"]}
            for x in _rows(data) if x["split"] == split]


def _foundations(x: dict) -> list[str]:
    return sorted({KEYMAP[k] for k in (x["kat2_moral_value"] or {})}, key=FOUNDATIONS.index)


def foundations_document(data: str) -> list[dict]:
    """Which foundations does a moralising snippet invoke? Both splits; multi-label (list); group = genre."""
    return [{"id": x["text_id"], "text": x["text"], "label": _foundations(x),
             "group": x["genre"], "genre": x["genre"], "split": x["split"]}
            for x in _rows(data) if x["contains_moralization"]]


def foundations_span(data: str) -> list[dict]:
    """One item per distinct value-expression span of a moralising snippet (character offsets); a span annotated
    with two foundations keeps both (multi-label); `label_first` is the first-annotated one (the --single run).
    `id` is the snippet (instance) id, so spans of one snippet share a fold and never serve as each other's donors."""
    rows = [x for x in _rows(data) if x["contains_moralization"]]
    spans = defaultdict(list)                     # (row index, start, end) -> [(pole, foundation)]
    for i, x in enumerate(rows):
        for pole, offs in (x["kat2_moral_value_slices"] or {}).items():
            for s, e in offs:
                spans[(i, s, e)].append((pole, KEYMAP[pole]))
    items = []
    for (i, s, e), lab in sorted(spans.items()):
        x = rows[i]
        fs = sorted({f for _, f in lab}, key=FOUNDATIONS.index)
        items.append({"id": x["text_id"], "text": x["text"], "start": s, "end": e, "label": fs, "label_first": lab[0][1],
                      "group": x["genre"], "instance": x["text_id"], "genre": x["genre"], "split": x["split"],
                      "poles": [p for p, _ in lab], "foundations": fs, "span_text": x["text"][s:e]})
    return items
