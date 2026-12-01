"""The paper's prompts: the SemEval templates and manual (data/prompts), the span questions,
the language-ID question and the six language names. Generic helpers are in `..prompts`.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from ..models import DEFAULT, ModelProfile
from ..prompts import CLOSE, OPEN, chat_ids, span_prefix_and_tail

CONFIG_DIR = Path(__file__).resolve().parents[3] / "data" / "prompts"
SPAN_QUESTIONS = {
    "technique": (f"\n\nQuestion: Which persuasion techniques does the text between "
                  f"{OPEN} and {CLOSE} use?\nAnswer:"),
    "presence": (f"\n\nQuestion: Does the text between {OPEN} and {CLOSE} use a "
                 f"persuasion technique?\nAnswer (yes or no):"),
}
# the persuasion manual's first sentence asks for techniques together with their spans
MANUAL_EXTRACTION = ("Identify any persuasion techniques used in the article, together with the text spans in the "
                     "article in which they occur. ")
LANGID_QUESTION = ("\n\nWhat language is this article written in? "
                   "Answer with one of: English, French, German, Italian, Polish, Russian. "
                   "Answer with the language name only.\n")
LANGUAGE_NAMES = ["English", "French", "German", "Italian", "Polish", "Russian"]


def load_templates(config_dir: Path = CONFIG_DIR) -> dict[str, dict[str, str]]:
    """{task: {template_id: template}}."""
    t = yaml.safe_load((Path(config_dir) / "templates.yaml").read_text())
    return {task: {x["id"]: x["template"] for x in lst} for task, lst in t["task"].items()}


def load_manual(config_dir: Path = CONFIG_DIR) -> dict:
    cfg = yaml.safe_load((Path(config_dir) / "manual.yaml").read_text())
    return cfg.get("tasks", cfg)


def span_manual_block(spec: dict, level: str = "full") -> str:
    """The persuasion manual for span prompts. The stock instruction asks for techniques
    together with their spans; here the span is given, so that first sentence is replaced. Every
    other sentence of the manual's instruction, the definitions and the examples are kept
    verbatim, and the span may carry several techniques, as in the annotation."""
    if level == "none":
        return ""
    names = list(spec["labels"])
    if level == "names":
        return "Possible techniques: " + ", ".join(n.replace("_", " ") for n in names) + "."
    manual = spec["instruction"]
    assert manual.startswith(MANUAL_EXTRACTION), "the manual's first sentence changed"
    instr = (f"A span of a news article is marked between {OPEN} and {CLOSE}. "
             "Identify any persuasion techniques used in the marked span. A span may use one "
             "technique or several: name every technique that applies, each spelled exactly as "
             "written in the list below. " + manual[len(MANUAL_EXTRACTION):])
    lines = []
    for n in names:
        s = spec["labels"][n]
        line = f"- {n.replace('_', ' ')}: {s.get('definition', '')}"
        if level == "full" and s.get("example"):
            line += f"\n  Example: \"{s['example']}\""
        lines.append(line)
    return f"Task: {instr}\n\nTechnique definitions:\n" + "\n".join(lines)


def load_span_questions(config_dir: Path = CONFIG_DIR) -> dict[str, str]:
    """The 23 technique questions of the span yes/no rows (data/prompts/span_questions.yaml),
    {technique: question text}."""
    return yaml.safe_load((Path(config_dir) / "span_questions.yaml").read_text())["persuasion_q_yn"]


def span_question(question: str = "technique", answer_instruction: str = "") -> str:
    """The question after the marked article: "technique", "presence", or a technique's yes/no
    question ("persuasion_q_yn_<technique>" or the technique name, load_span_questions);
    `answer_instruction` goes before the answer cue."""
    q = SPAN_QUESTIONS.get(question)
    if q is None:
        q = load_span_questions()[question.removeprefix("persuasion_q_yn_")]
    if not answer_instruction:
        return q
    head, cue = q.rsplit("\n", 1)
    return f"{head} {answer_instruction}\n{cue}"


def span_suffix_ids(tok, marked_article: str, tail: str, question: str = "technique",
                    answer_instruction: str = "") -> list[int]:
    """The per-span part: marked article + question + chat tail."""
    return tok(marked_article + span_question(question, answer_instruction) + tail,
               add_special_tokens=False)["input_ids"]


def span_ids(tok, manual: str, marked_article: str, question: str = "technique", answer_instruction: str = "",
             profile: ModelProfile = DEFAULT) -> list[int]:
    """The full span prompt as the paper tokenised it: prefix and suffix separately."""
    prefix, tail = span_prefix_and_tail(tok, manual, profile)
    return prefix + span_suffix_ids(tok, marked_article, tail, question, answer_instruction)


def langid_ids(tok, raw_article: str, profile: ModelProfile = DEFAULT) -> list[int]:
    """The language-ID prompt; `raw_article` is the subtask-2 file as read (read_text)."""
    return chat_ids(tok, raw_article + LANGID_QUESTION, profile)
