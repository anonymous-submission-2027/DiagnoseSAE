"""The SemEval loader on a synthetic bundle with the release's three traps: labels in the
other split's files, CRLF offsets, and span ends one character short before punctuation."""
from pathlib import Path

from diagnose_sae.semeval.articles import Article, load_documents, load_spans


def write(p: Path, text: str, crlf: bool = False):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def bundle(tmp_path: Path) -> Path:
    fr = tmp_path / "data" / "fr"
    # article 1: subtask-1 TRAIN, but its subtask-2/3 labels and file are in DEV
    art1 = "Titre\n\nLe premier paragraphe.\nUn traître absolu, disent-ils.\n"
    write(fr / "train-articles-subtask-1" / "article1.txt", art1, crlf=True)
    write(fr / "dev-articles-subtask-3" / "article1.txt", art1, crlf=True)
    # article 2: subtask-1 dev, annotated for persuasion with no technique
    art2 = "Titre deux\n\nRien ici.\n"
    write(fr / "dev-articles-subtask-1" / "article2.txt", art2)
    write(fr / "train-articles-subtask-3" / "article2.txt", art2)
    write(fr / "train-labels-subtask-1.txt", "1\topinion\n")
    write(fr / "dev-labels-subtask-1.txt", "2\treporting\n")
    write(fr / "dev-labels-subtask-2.txt", "1\tMorality,Politics\n")
    write(fr / "train-labels-subtask-2.txt", "2\tEconomic\n")
    write(fr / "dev-labels-subtask-3.txt", "1\t1\t\n1\t3\tName_Calling-Labeling\n")
    write(fr / "train-labels-subtask-3.txt", "2\t1\t\n2\t3\t\n")
    raw = Article(art1.replace("\n", "\r\n")).raw
    s = raw.index("traître")
    # released end one character short: "traître absol" before ","
    e = raw.index("absolu") + len("absol")
    write(fr / "dev-labels-subtask-3-spans" / "article1-labels-subtask-3.txt",
          f"1\tName_Calling-Labeling\t{s}\t{e}\n")
    return tmp_path


def test_labels_come_from_either_split(tmp_path):
    docs = {d.uuid: d for d in load_documents(bundle(tmp_path), languages=["fr"])}
    assert docs["1"].split == "train" and docs["1"].framing == ["Morality", "Politics"]
    assert docs["1"].persuasion == ["Name_Calling-Labeling"]
    assert docs["1"].persuasion_parents == ["Attack_on_Reputation"]
    assert docs["2"].persuasion == []                    # annotated, no technique: kept


def test_spans_survive_crlf_and_short_ends(tmp_path):
    b = bundle(tmp_path)
    (sp,) = load_spans(b, load_documents(b, languages=["fr"]))
    art = Article.read(b / "data/fr/dev-articles-subtask-3/article1.txt")
    assert "\r" in art.raw and sp["end_repaired"]
    cs, ce = art.span_in_text(sp["char_start"], sp["char_end"])
    assert art.text[cs:ce] == "traître absolu"
    assert art.marked(sp["char_start"], sp["char_end"]).count("[[traître absolu]]") == 1
    # read with universal newlines, the released offsets would mark the wrong text
    naive = art.text[sp["char_start"]:sp["char_end_semeval"]]
    assert naive != "traître absol"


def test_raw_and_text_offsets_round_trip():
    a = Article("ab\r\ncd\r\nef")
    for cs in range(len(a.text)):
        for ce in range(cs + 1, len(a.text) + 1):
            assert a.span_in_text(*a.raw_span(cs, ce)) == (cs, ce)
