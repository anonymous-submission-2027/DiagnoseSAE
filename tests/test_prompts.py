"""Prompt construction (no model needed). The prompts reproduce the paper's stored activations
exactly on the GPU (cosine 1.00000 for document, span and language-ID prompts)."""
from pathlib import Path

from diagnose_sae import prompts as P
from diagnose_sae.semeval import prompts as SP


def test_prompt_files_load():
    T, M = SP.load_templates(), SP.load_manual()
    assert {"genre", "topic", "framing", "persuasion"} <= set(T) <= set(M) | {"topic"}
    assert T["genre"]["genre_label"] == "{article}\n\nGenre:"
    assert len(M["framing"]["labels"]) == 14 and len(M["persuasion"]["labels"]) == 23


def test_manual_levels():
    spec = SP.load_manual()["genre"]
    assert P.manual_block(spec, "none") == ""
    assert P.manual_block(spec, "names") == "Possible labels: opinion, reporting, satire."
    full, defs = P.manual_block(spec, "full"), P.manual_block(spec, "definitions")
    assert full.startswith("Task: ") and "Label definitions:\n- opinion: " in full
    assert "Example:" in full and "Example:" not in defs


def test_span_manual_replaces_the_extraction_clause():
    block = SP.span_manual_block(SP.load_manual()["persuasion"], "full")
    assert block.startswith(f"Task: A span of a news article is marked between {P.OPEN} and {P.CLOSE}.")
    assert "together with the text spans" not in block
    assert block.count("\n- ") == 23


def test_document_prompt_puts_the_manual_first():
    assert P.document_prompt("{article}\n\nGenre:", "TEXT", "MANUAL") == "MANUAL\n\nTEXT\n\nGenre:"
    assert P.document_prompt("{article}\n\nGenre:", "TEXT") == "TEXT\n\nGenre:"


def test_prompt_files_of_the_moralization_example(tmp_path):
    """load_prompts: arms, for_each expansion, manual.from, and the rendered prompt."""
    from diagnose_sae.prompts import load_prompts
    root = Path(__file__).resolve().parents[1] / "examples" / "moralization" / "prompts"
    b = load_prompts(root / "binary.yaml")
    assert list(b) == ["manual", "basic"] and b["manual"].classes == ["Ja", "Nein"] and b["manual"].yesno
    assert b["manual"].manual.startswith(b["basic"].manual) and len(b["manual"].manual) > len(b["basic"].manual)
    d = load_prompts(root / "foundations_document.yaml")
    assert len(d) == 7 and d["yn_Fairness"].classes == ["Ja", "Nein"] and "Fairness" in d["yn_Fairness"].template
    assert d["yn_Fairness"].yesno and not d["multi"].yesno and d["multi"].classes[0] == "Fürsorge"
    s = load_prompts(root / "foundations_span.yaml")
    assert s["multi"].manual == d["multi"].manual                     # manual: {from: foundations_document.yaml}
    assert "{span}" in s["multi_q"].template and "{article}" in s["multi_q"].template
    p = b["basic"].prompt("Ein Satz.")
    assert p.startswith(b["basic"].manual) and p.endswith("Antwort:") and "Ein Satz." in p
    assert "Ein Satz." not in b["basic"].prior() and b["basic"].prior().endswith("Antwort:")
    # a minimal file with a label spec as the manual
    f = tmp_path / "stance.yaml"
    f.write_text("""
manual:
  instruction: Classify the stance.
  labels: {positive: {definition: Recommends.}, negative: {definition: Advises against.}}
  level: definitions
template: |-
  {article}

  Stance:
classes: [positive, negative]
""")
    one = load_prompts(f)["default"]
    assert one.manual.startswith("Task: Classify the stance.") and one.prompt("x").endswith("x\n\nStance:")


def test_span_yesno_questions_cover_the_manual():
    q = SP.load_span_questions()
    assert list(q) == list(SP.load_manual()["persuasion"]["labels"]) and len(q) == 23
    for t, text in q.items():
        assert text.startswith("\n\nQuestion: Does the text between [[ and ]] use the persuasion technique")
        assert text.endswith("\nAnswer (yes or no):") and t.split("-")[0].replace("_", " ") in text
    assert SP.span_question("persuasion_q_yn_Doubt") == SP.span_question("Doubt") == q["Doubt"]
    assert SP.span_question("Doubt", "Answer briefly.").endswith("Answer briefly.\nAnswer (yes or no):")
