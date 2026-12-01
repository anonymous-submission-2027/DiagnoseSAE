"""Build prompts: a prompt file in YAML (`load_prompts`), a manual block from a label spec, a
document prompt from a template, the chat wrapping, and the cacheable span prefix. The paper's own
prompt texts (SemEval templates and manual, span questions, language-ID question) are in
`semeval.prompts`.

A prompt file holds one prompt or several named arms:

    manual: |                      # optional: text shown before the template, or a label spec
      Task: ...                    #   {instruction, labels: {name: {definition, example}}, level}
    template: |                    # {article} is the document; span prompts may also use {span}
      Text:
      {article}

      Stance:
    classes: [positive, negative]  # the label names as the prompt lists them
    yesno: false                   # true: read as one yes/no question (the first class is "yes")
    answer_instruction: ""         # optional last line of the user message, e.g. LABEL_ONLY
    arms:                          # optional variants; each overrides the keys above
      basic: {manual: "..."}
      yn_{name}:                   # a key with {name} is expanded over for_each
        for_each: {name: [A, B]}
        template: "... {name} ..."
        classes: [Yes, No]
        yesno: true

`manual: {from: other.yaml}` takes the manual of another prompt file (relative path).

Manual levels:
- "none": no manual
- "names": label names only
- "definitions": label names, label definitions
- "full": instruction definition and example per label
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .models import DEFAULT, ModelProfile

OPEN, CLOSE = "[[", "]]"          # span markers
# a sentence that can be added to any prompt so that the answer starts with a label (a model that
# opens its answer with a preamble puts little first-token probability on the labels); a changed
# prompt, to be reported as such
LABEL_ONLY = "Answer with the label only and do not output anything else."


def manual_block(spec: dict, level: str = "full") -> str:
    """The manual preceding a document prompt, for one task's entry of manual.yaml."""
    if level == "none":
        return ""
    names = list(spec["labels"])
    if level == "names":
        return "Possible labels: " + ", ".join(n.replace("_", " ") for n in names) + "."
    lines = []
    for n in names:
        s = spec["labels"][n]
        line = f"- {n.replace('_', ' ')}: {s.get('definition', '')}"
        if level == "full" and s.get("example"):
            line += f"\n  Example: \"{s['example']}\""
        lines.append(line)
    return f"Task: {spec['instruction']}\n\nLabel definitions:\n" + "\n".join(lines)


def document_prompt(template: str, article: str, manual: str = "", answer_instruction: str = "") -> str:
    """`answer_instruction` (for example LABEL_ONLY) becomes the last line of the user message."""
    p = template.replace("{article}", article)
    if answer_instruction:
        p = f"{p}\n\n{answer_instruction}"
    return f"{manual}\n\n{p}" if manual else p


def prior_prompt(template: str, manual: str = "") -> str:
    """A document prompt with the article removed (and the blank lines it leaves): the label-free
    prior that PMI subtracts (ladder.decide.calibrate). The same for every document."""
    cue = template.replace("{article}", "")
    while "\n\n\n" in cue:
        cue = cue.replace("\n\n\n", "\n\n")
    cue = cue.strip("\n")
    return f"{manual}\n\n{cue}" if manual else cue


def chat_text(tok, content: str, profile: ModelProfile = DEFAULT) -> str:
    """`content` as one user turn with the generation prompt: the prompt whose last token is the
    read position."""
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True, **profile.chat_kwargs)


def chat_ids(tok, content: str, profile: ModelProfile = DEFAULT) -> list[int]:
    """Token ids of `content` as one user turn, with the generation prompt."""
    return tok(chat_text(tok, content, profile), add_special_tokens=False)["input_ids"]


def document_ids(tok, template: str, article: str, manual: str = "", answer_instruction: str = "",
                 profile: ModelProfile = DEFAULT) -> list[int]:
    return chat_ids(tok, document_prompt(template, article, manual, answer_instruction), profile)


def span_prefix_and_tail(tok, manual: str, profile: ModelProfile = DEFAULT) -> tuple[list[int], str]:
    """The cacheable prefix (chat head + manual) as token ids, and the chat tail that
    follows the user content (as text)."""
    head, tail = chat_text(tok, (manual + "\n\n" if manual else "") + "\x00", profile).split("\x00", 1)
    return tok(head, add_special_tokens=False)["input_ids"], tail


# ---- prompt files -----------------------------------------------------------------------------

_SPEC_KEYS = ("manual", "template", "classes", "yesno", "answer_instruction", "one_char", "listed")


@dataclass
class PromptSpec:
    """One prompt: what a document is wrapped in, and how its answer is read."""
    name: str
    template: str
    classes: list[str]
    manual: str = ""
    yesno: bool = False
    answer_instruction: str = ""
    one_char: str = "listed"
    listed: dict[str, str] | None = None
    slots: dict[str, str] = field(default_factory=dict)   # the for_each values this arm was expanded with
    extra: dict = field(default_factory=dict)      # any other keys of the file, kept for the caller

    def _fill(self, text: str, slots: dict[str, str]) -> str:
        for k, v in slots.items():
            text = text.replace("{" + k + "}", v)
        return text

    def prompt(self, article: str, **slots: str) -> str:
        """The user message for one document (manual, template with the article, answer instruction)."""
        return document_prompt(self._fill(self.template, slots), article, self.manual, self.answer_instruction)

    def prior(self, **slots: str) -> str:
        """The same with the article slot empty: the content-free prompt of the label-free correction."""
        return prior_prompt(self._fill(self.template, slots), self.manual)

    def ids(self, tok, article: str, profile: ModelProfile = DEFAULT, **slots: str) -> list[int]:
        return chat_ids(tok, self.prompt(article, **slots), profile)

    def prior_ids(self, tok, profile: ModelProfile = DEFAULT, **slots: str) -> list[int]:
        return chat_ids(tok, self.prior(**slots), profile)


def manual_text(manual, base: Path | None = None) -> str:
    """A manual entry of a prompt file as text: a string, a label spec (rendered by `manual_block` at its
    `level`, default "full"), or {from: <file>} (that file's manual)."""
    if manual is None:
        return ""
    if isinstance(manual, str):
        return manual
    if "from" in manual:
        other = (base or Path(".")) / manual["from"]
        return manual_text(yaml.safe_load(other.read_text()).get("manual"), other.parent)
    return manual_block(manual, manual.get("level", "full"))


def load_prompts(path: str | Path) -> dict[str, PromptSpec]:
    """{arm: PromptSpec} from a prompt file; a file without `arms` gives one arm, "default"."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    top = {k: v for k, v in cfg.items() if k != "arms"}
    arms = cfg.get("arms") or {"default": {}}
    out: dict[str, PromptSpec] = {}
    for key, over in arms.items():
        over = dict(over or {})
        each = over.pop("for_each", None)
        variants = [({}, key)]
        if each:
            (slot, values), = each.items()
            variants = [({slot: v}, key.replace("{" + slot + "}", v)) for v in values]
        for fill, name in variants:
            d = {**top, **over}
            def sub(x):
                if isinstance(x, str):
                    for k, v in fill.items():
                        x = x.replace("{" + k + "}", v)
                return x
            d = {k: (sub(v) if k != "manual" or isinstance(v, str) else v) for k, v in d.items()}
            if "template" not in d or "classes" not in d:
                raise ValueError(f"{path}: arm {name!r} needs `template` and `classes`")
            out[name] = PromptSpec(name=name, template=d["template"], classes=[str(c) for c in d["classes"]],
                                   manual=manual_text(d.get("manual"), path.parent), yesno=bool(d.get("yesno", False)),
                                   answer_instruction=d.get("answer_instruction", "") or "",
                                   one_char=d.get("one_char", "listed"), listed=d.get("listed"), slots=dict(fill),
                                   extra={k: v for k, v in d.items() if k not in _SPEC_KEYS})
    return out
