"""runner: task files, loaders, per-arm gold (no model)."""
import os
from pathlib import Path

import pytest

from diagnose_sae.prompts import PromptSpec
from diagnose_sae.runner import arm_gold, load_items, load_task

ROOT = Path(__file__).resolve().parents[1]


def test_arm_gold():
    yn = PromptSpec("yn_B", "t", ["Ja", "Nein"], yesno=True, slots={"name": "B"})
    assert arm_gold(yn, ["A", "B"]) == "Ja" and arm_gold(yn, ["A"]) == "Nein" and arm_gold(yn, "Ja") == "Ja"
    multi = PromptSpec("multi", "t", ["A", "B", "C"])
    assert arm_gold(multi, ["A", "C"]) == "A|C" and arm_gold(multi, "B") == "B"


def test_task_file_and_loader(tmp_path, monkeypatch):
    (tmp_path / "ld.py").write_text(
        "def items(data, split='test'):\n"
        "    return [{'id': 'a', 'text': 'Ein Satz hier.', 'label': ['X'], 'group': 'g1', 'start': 4, 'end': 8},\n"
        "            {'id': 'b', 'text': 'Noch einer.', 'label': ['Y', 'X'], 'group': 'g2', 'start': 0, 'end': 4}]\n")
    (tmp_path / "p.yaml").write_text(
        "manual: M\ntemplate: |-\n  {article}\n  Q {span}?\nclasses: [X, Y]\narms:\n  multi: {}\n"
        "  yn_{name}: {for_each: {name: [X, Y]}, template: 'Is {name} in {article}?', classes: [Ja, Nein], yesno: true}\n")
    (tmp_path / "task.yaml").write_text(
        "loader: ld.py:items\nloader_args:\n  data: ${CORPUS_TEST}\nprompts: p.yaml\nunit: span\n"
        "model:\n  profile: google/gemma-4-E4B-it\n  dir: ${MODEL_TEST}\nout: out\n")
    monkeypatch.setenv("CORPUS_TEST", "corpus.json")
    monkeypatch.setenv("MODEL_TEST", "/m")
    t = load_task(tmp_path / "task.yaml")
    assert t.unit == "span" and t.out == tmp_path / "out" and t.model["dir"] == "/m"
    items = load_items(t)
    assert items[0]["span_text"] == "Satz" and items[0]["marked"] == "Ein [[Satz]] hier."
    specs = t.prompts()
    assert list(specs) == ["multi", "yn_X", "yn_Y"] and specs["yn_Y"].slots == {"name": "Y"}
    assert [arm_gold(specs["yn_X"], it["label"]) for it in items] == ["Ja", "Ja"]
    assert [arm_gold(specs["yn_Y"], it["label"]) for it in items] == ["Nein", "Ja"]
    assert [arm_gold(specs["multi"], it["label"]) for it in items] == ["X", "Y|X"]
    assert specs["multi"].prompt("T", span="S") == "M\n\nT\nQ S?"
    monkeypatch.delenv("MODEL_TEST")
    with pytest.raises(KeyError):
        load_task(tmp_path / "task.yaml").model


def test_moralization_task_files_parse():
    os.environ.setdefault("CORPUS", "unset.json")
    os.environ.setdefault("MODEL_DIR", "unset")
    for name, n_arms in (("binary", 2), ("foundations_document", 7), ("foundations_span", 9)):
        t = load_task(ROOT / "examples" / "moralization" / f"{name}.yaml")
        assert len(t.prompts()) == n_arms and t.unit == ("span" if name.endswith("span") else "document")
