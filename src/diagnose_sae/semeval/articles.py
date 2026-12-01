"""SemEval-2023 Task 3 (news genre, framing, persuasion) in the six languages we use.

The dataset is not redistributable: obtain it from the task organisers and point
`bundle` at the extracted `semeval2023task3bundle-v4` directory.

Three properties of the release that this loader handles, all of which silently change
results if missed (docs/apply_to_your_task.md, "Implementation notes: Data"):

1. The train/dev split differs between subtasks. For fr/de/it/pl/ru the organisers
   split subtask 1 (genre) differently from subtasks 2-3 (framing, persuasion): an
   article can be subtask-1 train but subtask-2/3 dev. Labels and spans are therefore
   looked up per article in BOTH splits' label files. Reading only the same split's file
   leaves 37% of non-English articles without framing/persuasion labels and loses 28% of
   the gold spans. The article set and its `split` are subtask 1's.
2. Span offsets count carriage returns. About half of the non-English article files use
   CRLF line endings; the gold offsets index the file with its `\\r` kept. Reading the
   file with universal newlines shifts every later span. `Article` keeps both views:
   `.text` (no `\\r`, what a model is shown) and the raw offsets, converted on demand.
3. Span ends in the non-English files are one character short when the span's last word
   is directly followed by punctuation (24-38% of spans). `load_spans` repairs these
   (`repair_ends=True`) and keeps the released end in `char_end_semeval`.

An article whose persuasion label set is empty was annotated and has no technique (the
gold file lists its paragraphs with an empty technique column): a negative, not a gap.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .hierarchy import CHILD_TO_PARENT

LANGUAGES = ["en", "fr", "de", "it", "pl", "ru"]
BUNDLE_DIR = {"en": "en", "fr": "fr", "de": "ge", "it": "it", "pl": "po", "ru": "ru"}
SPLITS = ("train", "dev")
REPAIR_LANGUAGES = {"fr", "de", "it", "pl", "ru"}


# ----------------------------------------------------------------------------- text

class Article:
    """One article file: `.text` without `\\r`, and maps between raw offsets (as in the
    gold span files) and offsets into `.text`."""

    def __init__(self, raw: str):
        self.raw = raw
        self.text = raw.replace("\r", "")
        self._cr = [i for i, c in enumerate(raw) if c == "\r"]
        self._raw_pos = [i for i, c in enumerate(raw) if c != "\r"] + [len(raw)]

    @classmethod
    def read(cls, path: Path) -> "Article":
        return cls(Path(path).read_bytes().decode("utf-8", errors="replace"))

    def to_text(self, i: int) -> int:
        """Raw offset -> offset in `.text`."""
        return i - bisect_left(self._cr, i)

    def span_in_text(self, s: int, e: int) -> tuple[int, int]:
        """Raw span [s, e) -> the same characters in `.text`."""
        return self.to_text(s), self.to_text(e)

    def raw_span(self, cs: int, ce: int) -> tuple[int, int]:
        """Span [cs, ce) of `.text` -> raw offsets (never swallows a trailing `\\r`)."""
        return self._raw_pos[cs], (self._raw_pos[ce - 1] + 1 if ce > cs else self._raw_pos[cs])

    def marked(self, s: int, e: int, open_: str = "[[", close: str = "]]") -> str:
        """`.text` with the raw span [s, e) wrapped in markers."""
        a, b = self.span_in_text(s, e)
        return self.text[:a] + open_ + self.text[a:b] + close + self.text[b:]


def article_path(bundle: Path, lang: str, uid: str, subtask: int = 3, split: str | None = None) -> Path | None:
    """The article file for a subtask, looked up in `split` first, then in both splits."""
    for sp in ((split,) if split else ()) + SPLITS:
        p = Path(bundle) / "data" / BUNDLE_DIR[lang] / f"{sp}-articles-subtask-{subtask}" / f"article{uid}.txt"
        if p.exists():
            return p
    return None


def document_text(path: Path) -> str:
    """The document as the paper's document-level prompts show it: title and non-blank
    paragraphs of the subtask-1 file, joined by blank lines."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    title = lines[0].strip() if lines else ""
    paragraphs = [ln for ln in lines[1:] if ln.strip()]
    return "\n\n".join(([title] if title else []) + paragraphs)


# ----------------------------------------------------------------------------- labels

def _rows(path: Path):
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield line.split("\t")


def _labels(lang_dir: Path):
    """genre, framing, persuasion (article-level union of paragraph techniques) and raw
    spans per article, from BOTH splits' label files."""
    genre, framing, persuasion, spans = {}, {}, defaultdict(set), defaultdict(list)
    for sp in SPLITS:
        for p in _rows(lang_dir / f"{sp}-labels-subtask-1.txt"):
            genre[p[0]] = p[1]
        for p in _rows(lang_dir / f"{sp}-labels-subtask-2.txt"):
            framing[p[0]] = p[1].split(",") if len(p) > 1 and p[1] else []
        for p in _rows(lang_dir / f"{sp}-labels-subtask-3.txt"):
            persuasion[p[0]].update(p[2].split(",") if len(p) > 2 and p[2] else [])
        span_dir = lang_dir / f"{sp}-labels-subtask-3-spans"
        if span_dir.is_dir():
            for f in sorted(span_dir.iterdir()):
                for p in _rows(f):
                    if len(p) == 4:
                        spans[p[0]].append((p[1], int(p[2]), int(p[3])))
    return genre, framing, dict(persuasion), dict(spans)


@dataclass
class Document:
    uuid: str
    lang: str
    split: str                      # subtask 1's split
    genre: str
    framing: list[str]
    persuasion: list[str]           # may be empty: annotated, no technique
    path: Path = field(repr=False)  # the subtask-1 article file

    @property
    def persuasion_parents(self) -> list[str]:
        return sorted({CHILD_TO_PARENT[t] for t in self.persuasion})

    @property
    def text(self) -> str:
        return document_text(self.path)


def load_documents(bundle: Path, languages=LANGUAGES) -> list[Document]:
    """Every subtask-1 train+dev article with its genre, framing and persuasion labels
    (1,592 documents for the six languages). Raises if an article lacks a label: with
    labels read from both splits, every one of them has all three."""
    out = []
    for lang in languages:
        lang_dir = Path(bundle) / "data" / BUNDLE_DIR[lang]
        genre, framing, persuasion, _ = _labels(lang_dir)
        for sp in SPLITS:
            for f in sorted((lang_dir / f"{sp}-articles-subtask-1").glob("article*.txt")):
                u = f.stem.removeprefix("article")
                if u not in genre or u not in framing or u not in persuasion:
                    raise ValueError(f"{lang} article {u}: missing genre/framing/persuasion label")
                out.append(Document(u, lang, sp, genre[u], sorted(framing[u]), sorted(persuasion[u]), f))
    return sorted(out, key=lambda d: (LANGUAGES.index(d.lang), d.uuid))


# ----------------------------------------------------------------------------- spans

def repaired_end(text: str, ce: int) -> int:
    """`ce` extended by one character if it cuts the last word one short before
    punctuation (property 3 in the module docstring)."""
    if 0 < ce < len(text) and text[ce - 1].isalnum() and text[ce].isalnum():
        nxt = text[ce + 1] if ce + 1 < len(text) else None
        if nxt is None or (not nxt.isalnum() and not nxt.isspace()):
            return ce + 1
    return ce


def load_spans(bundle: Path, documents: list[Document] | None = None, repair_ends: bool = True) -> list[dict]:
    """Gold persuasion spans of the documents (default: load_documents), one unit per
    (article, start, end); techniques sharing exact offsets are grouped into one
    multi-label unit. Offsets are raw (as released, `\\r` counted); use
    Article.span_in_text / Article.marked to show them. Spans of articles outside the
    document set (20 English subtask-3-only articles) are not included."""
    documents = documents if documents is not None else load_documents(bundle)
    by_lang = defaultdict(list)
    for d in documents:
        by_lang[d.lang].append(d)
    out = []
    for lang, docs in by_lang.items():
        _, _, _, spans = _labels(Path(bundle) / "data" / BUNDLE_DIR[lang])
        for d in docs:
            if d.uuid not in spans:
                continue
            art = Article.read(article_path(bundle, lang, d.uuid, 3, d.split))
            grouped = defaultdict(list)
            for tech, s, e in spans[d.uuid]:
                grouped[(s, e)].append(tech)
            for (s, e), techs in sorted(grouped.items()):
                if not (0 <= s < e <= len(art.raw)):
                    continue
                cs, ce = art.span_in_text(s, e)
                if not art.text[cs:ce].strip():
                    continue
                e2 = e
                if repair_ends and lang in REPAIR_LANGUAGES:
                    ce2 = repaired_end(art.text, ce)
                    if ce2 != ce:
                        e2 = art.raw_span(cs, ce2)[1]
                out.append({"id": f"{d.uuid}:{s}:{e}", "lang": lang, "split": d.split, "article_uuid": d.uuid,
                            "char_start": s, "char_end": e2, "char_end_semeval": e, "end_repaired": e2 != e,
                            "techniques": sorted(set(techs)),
                            "parents": sorted({CHILD_TO_PARENT[t] for t in techs})})
    return out


# ----------------------------------------------------------------------------- token frame

def token_frame(bundle: Path, tok, cache: Path | None = None, languages=LANGUAGES) -> tuple[np.ndarray, dict[str, int]]:
    """The vocabulary the token null draws from, and each article's length in tokens.

    frame   sorted ids of every token occurring in any article file of the release (all subtasks)
    counts  {article id: number of tokens}, from the subtask-1 copy where there is one (the
            subtasks' copies of an article differ in whitespace and, for a few, in wording, so
            the length covariate must come from one named copy)

    Both depend on the tokenizer: build one frame per model. `cache`: a JSON file to reuse."""
    import json
    if cache is not None and Path(cache).exists():
        d = json.loads(Path(cache).read_text())
        if d.get("langs") != list(languages):
            raise ValueError(f"{cache} was built for {d.get('langs')}, not {list(languages)}")
        return np.array(d["frame"]), d["counts"]
    frame: set[int] = set(); counts: dict[str, int] = {}
    for lang in languages:
        files = sorted((Path(bundle) / "data" / BUNDLE_DIR[lang]).glob("*-articles-*/article*.txt"))
        if not files:
            raise ValueError(f"no articles found for {lang} under {bundle}")
        for f in files:
            ids = tok(f.read_text(), add_special_tokens=False)["input_ids"]
            frame.update(ids)
            key = f.stem.removeprefix("article")
            if key not in counts or "subtask-1" in f.parent.name:
                counts[key] = len(ids)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps({"frame": sorted(frame), "counts": counts, "langs": list(languages)}))
    return np.array(sorted(frame)), counts
